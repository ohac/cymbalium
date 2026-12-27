//! All Host spans must belong to live Guest allocations. No raw pointer
//! dereference or slice over Rust's stack, static data or engine heap.
use super::*;
use functone_plugin_sdk::{self as sdk, GuestMemory, SdkError};
use std::cell::RefCell;
#[cfg(not(feature = "external-input"))]
use v2::Status::PluginError;
use v2::{
    ProcessRequest,
    Status::{InvalidBuffer, InvalidHandle, InvalidRequest, ResourceLimit, Unsupported},
};

struct Allocation {
    ptr: u32,
    align: u32,
    bytes: Vec<u8>,
    padding: usize,
}

impl Allocation {
    fn data(&self) -> &[u8] {
        &self.bytes[self.padding..]
    }
}

#[derive(Default)]
struct Heap(Vec<Allocation>);

impl Heap {
    fn alloc(&mut self, size: u32, align: u32) -> u32 {
        if self.0.len() >= 16
            || !(1..=524288).contains(&size)
            || !align.is_power_of_two()
            || align > 8
        {
            return 0;
        }
        let mut bytes = vec![0; (size + align - 1) as usize];
        let padding = bytes.as_ptr().align_offset(align as usize);
        bytes.truncate(size as usize + padding);
        #[cfg(target_arch = "wasm32")]
        let ptr = bytes[padding..].as_ptr() as u32;
        #[cfg(not(target_arch = "wasm32"))]
        let ptr = (1..=16)
            .map(|slot| slot * 524288)
            .find(|p| self.0.iter().all(|a| a.ptr != *p))
            .unwrap();
        self.0.push(Allocation {
            ptr,
            align,
            bytes,
            padding,
        });
        ptr
    }
    fn record(&self, ptr: u32, len: u32) -> Result<&[u8], Status> {
        self.0
            .iter()
            .find(|a| a.ptr == ptr && ptr.is_multiple_of(8) && a.data().len() == len as usize)
            .map(Allocation::data)
            .ok_or(InvalidBuffer)
    }
}

impl GuestMemory for Heap {
    fn len(&self) -> u64 {
        #[cfg(target_arch = "wasm32")]
        {
            (std::arch::wasm32::memory_size(0) as u64) * 65536
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            64 << 20
        }
    }
    fn read(&self, ptr: u32, out: &mut [u8]) -> Result<(), SdkError> {
        let bytes = self
            .0
            .iter()
            .find_map(|a| {
                let offset = ptr.checked_sub(a.ptr)? as usize;
                a.data().get(offset..offset.checked_add(out.len())?)
            })
            .ok_or(SdkError::InvalidEntry)?;
        out.copy_from_slice(bytes);
        Ok(())
    }
}

#[derive(Default)]
struct Guest {
    heap: Heap,
    serial: u32,
    live: Option<Instrument>,
}
impl Guest {
    fn create(&mut self, p: u32, n: u32) -> Result<u32, Status> {
        if self.live.is_some() {
            return Err(ResourceLimit);
        }
        let r = CreateRequest::decode(self.heap.record(p, n)?).map_err(|_| InvalidRequest)?;
        let params =
            sdk::decode_parameters_from(&self.heap, r.parameter_table_ptr, r.parameter_count)
                .map_err(|_| InvalidRequest)?;
        self.serial = self.serial.checked_add(1).ok_or(ResourceLimit)?;
        self.live = Some(Instrument::create(r, &params)?);
        Ok(self.serial)
    }

    #[cfg(not(feature = "external-input"))]
    fn process(&mut self, p: u32, n: u32) -> Result<(), Status> {
        let r = ProcessRequest::decode(self.heap.record(p, n)?).map_err(|_| InvalidRequest)?;
        let inst = self
            .live
            .as_mut()
            .filter(|_| self.serial == r.instrument_handle)
            .ok_or(InvalidHandle)?;
        if r.input_port_count != 0 || r.output_port_count != 1 {
            return Err(Unsupported);
        }
        let table = if r.event_count == 0 {
            &[][..]
        } else {
            self.heap
                .record(r.event_table_ptr, r.event_count * v2::EVENT_BYTES as u32)?
        };
        let events = sdk::v2::decode_event_batch(table, r.event_count, r.frame_count)
            .map_err(|_| InvalidBuffer)?;
        let desc = self
            .heap
            .record(r.output_buffer_table_ptr, v2::BUFFER_BYTES as u32)?;
        let (d, span) = sdk::v2::decode_buffer(desc, r.frame_count, self.heap.len())
            .map_err(|_| InvalidBuffer)?;
        if d.port_ordinal != 0
            || d.channel_count != 1
            || [p, r.output_buffer_table_ptr, r.event_table_ptr].contains(&d.data_ptr)
        {
            return Err(InvalidBuffer);
        }
        // Exact base + size also excludes partial overlaps with any other allocation.
        let a = self
            .heap
            .0
            .iter_mut()
            .find(|a| a.ptr == d.data_ptr && a.data().len() == span.len())
            .ok_or(InvalidBuffer)?;
        let mut samples = vec![0.; r.frame_count as usize];
        inst.process(r.block_start_frame, &events, &mut samples)?;
        for (dst, x) in a.bytes[a.padding..]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(samples)
        {
            dst.copy_from_slice(
                &v2::quantize_q4_28(x)
                    .map_err(|_| PluginError)?
                    .to_le_bytes(),
            );
        }
        Ok(())
    }

    #[cfg(feature = "external-input")]
    fn process(&mut self, p: u32, n: u32) -> Result<(), Status> {
        let r = ProcessRequest::decode(self.heap.record(p, n)?).map_err(|_| InvalidRequest)?;
        let inst = self
            .live
            .as_mut()
            .filter(|_| self.serial == r.instrument_handle)
            .ok_or(InvalidHandle)?;
        if r.input_port_count != 1 || r.output_port_count != 1 {
            return Err(Unsupported);
        }
        let event_bytes = r
            .event_count
            .checked_mul(v2::EVENT_BYTES as u32)
            .ok_or(InvalidBuffer)?;
        let events_raw = if r.event_count == 0 {
            &[][..]
        } else {
            self.heap.record(r.event_table_ptr, event_bytes)?
        };
        let events = sdk::v2::decode_event_batch(events_raw, r.event_count, r.frame_count)
            .map_err(|_| InvalidBuffer)?;
        let input_table = self
            .heap
            .record(r.input_buffer_table_ptr, v2::BUFFER_BYTES as u32)?;
        let output_table = self
            .heap
            .record(r.output_buffer_table_ptr, v2::BUFFER_BYTES as u32)?;
        let (input_desc, input_span) =
            sdk::v2::decode_buffer(input_table, r.frame_count, self.heap.len())
                .map_err(|_| InvalidBuffer)?;
        let (output_desc, output_span) =
            sdk::v2::decode_buffer(output_table, r.frame_count, self.heap.len())
                .map_err(|_| InvalidBuffer)?;
        if input_desc.port_ordinal != 0
            || output_desc.port_ordinal != 0
            || input_desc.channel_count != 1
            || output_desc.channel_count != 1
            || r.input_buffer_table_ptr == r.output_buffer_table_ptr
            || Self::overlaps(
                input_desc.data_ptr,
                input_desc.data_len_bytes,
                output_desc.data_ptr,
                output_desc.data_len_bytes,
            )
        {
            return Err(InvalidBuffer);
        }
        let event_len = event_bytes;
        let metadata = [
            (p, n),
            (r.event_table_ptr, event_len),
            (r.input_buffer_table_ptr, v2::BUFFER_BYTES as u32),
            (r.output_buffer_table_ptr, v2::BUFFER_BYTES as u32),
        ];
        for (ptr, len) in metadata {
            if len != 0
                && (Self::overlaps(input_desc.data_ptr, input_desc.data_len_bytes, ptr, len)
                    || Self::overlaps(output_desc.data_ptr, output_desc.data_len_bytes, ptr, len))
            {
                return Err(InvalidBuffer);
            }
        }
        let mut input_bytes = vec![0; input_span.len()];
        self.heap
            .read(input_desc.data_ptr, &mut input_bytes)
            .map_err(|_| InvalidBuffer)?;
        let input = input_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| i32::from_le_bytes(*bytes))
            .collect::<Vec<_>>();
        let mut output = vec![0i32; r.frame_count as usize];
        inst.process_audio(r.block_start_frame, &events, &input, &mut output)?;
        let allocation = self
            .heap
            .0
            .iter_mut()
            .find(|a| a.ptr == output_desc.data_ptr && a.data().len() == output_span.len())
            .ok_or(InvalidBuffer)?;
        for (dst, sample) in allocation.bytes[allocation.padding..]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(output)
        {
            dst.copy_from_slice(&sample.to_le_bytes());
        }
        Ok(())
    }

    #[cfg(feature = "external-input")]
    fn overlaps(a: u32, a_len: u32, b: u32, b_len: u32) -> bool {
        let a_start = u64::from(a);
        let b_start = u64::from(b);
        let a_end = a_start + u64::from(a_len);
        let b_end = b_start + u64::from(b_len);
        a_start < b_end && b_start < a_end
    }

    fn handle(&mut self, p: u32, n: u32, destroy: bool) -> Result<(), Status> {
        let bytes = self.heap.record(p, n)?;
        let r = if destroy {
            sdk::v2::decode_destroy(bytes)
        } else {
            sdk::v2::decode_reset(bytes)
        }
        .map_err(|_| InvalidRequest)?;
        let inst = self
            .live
            .as_mut()
            .filter(|_| self.serial == r.instrument_handle)
            .ok_or(InvalidHandle)?;
        if destroy {
            self.live = None;
        } else {
            inst.reset();
        }
        Ok(())
    }
}

thread_local! {static GUEST:RefCell<Guest>=RefCell::default();}

#[cfg_attr(target_arch = "wasm32", no_mangle)]
pub extern "C" fn functone_abi_version() -> u32 {
    v2::ABI_VERSION
}
#[cfg_attr(target_arch = "wasm32", no_mangle)]
pub extern "C" fn functone_alloc(size: u32, align: u32) -> u32 {
    GUEST.with_borrow_mut(|g| g.heap.alloc(size, align))
}
#[cfg_attr(target_arch = "wasm32", no_mangle)]
pub extern "C" fn functone_dealloc(ptr: u32, size: u32, align: u32) -> u32 {
    GUEST.with_borrow_mut(|g| {
        let Some(i) = g
            .heap
            .0
            .iter()
            .position(|a| a.ptr == ptr && a.align == align && a.data().len() == size as usize)
        else {
            return InvalidBuffer as u32;
        };
        g.heap.0.swap_remove(i);
        0
    })
}
#[cfg_attr(target_arch = "wasm32", no_mangle)]
pub extern "C" fn functone_v2_instrument_create(p: u32, n: u32) -> u32 {
    GUEST.with_borrow_mut(|g| g.create(p, n).unwrap_or(0))
}
fn status(r: Result<(), Status>) -> u32 {
    r.err().unwrap_or(Status::Ok) as u32
}
#[cfg_attr(target_arch = "wasm32", no_mangle)]
pub extern "C" fn functone_v2_process(p: u32, n: u32) -> u32 {
    GUEST.with_borrow_mut(|g| status(g.process(p, n)))
}
#[cfg_attr(target_arch = "wasm32", no_mangle)]
pub extern "C" fn functone_v2_reset(p: u32, n: u32) -> u32 {
    GUEST.with_borrow_mut(|g| status(g.handle(p, n, false)))
}
#[cfg_attr(target_arch = "wasm32", no_mangle)]
pub extern "C" fn functone_v2_instrument_destroy(p: u32, n: u32) -> u32 {
    GUEST.with_borrow_mut(|g| status(g.handle(p, n, true)))
}

#[cfg(all(test, not(target_arch = "wasm32"), not(feature = "external-input")))]
mod tests {
    use super::*;
    use v2::{BufferDescriptor, HandleRequest};
    fn upload(bytes: &[u8]) -> u32 {
        let ptr = functone_alloc(bytes.len() as u32, 8);
        GUEST.with_borrow_mut(|g| {
            let a = g.heap.0.last_mut().unwrap();
            a.bytes[a.padding..].copy_from_slice(bytes);
        });
        ptr
    }
    #[test]
    fn lifecycle_and_spans() {
        assert_eq!(functone_abi_version(), 2);
        assert_eq!(functone_alloc(u32::MAX, 8), 0);
        assert_eq!(functone_alloc(64, 3), 0);
        let req = upload(&crate::tests::request().encode());
        assert_eq!(functone_v2_instrument_create(req + 1, 64), 0);
        assert_eq!(functone_v2_instrument_create(req, 63), 0);
        let h = functone_v2_instrument_create(req, 64);
        assert_ne!(h, 0);
        let handle = upload(
            &HandleRequest {
                instrument_handle: h,
                flags: 0,
            }
            .encode(false),
        );
        let audio = functone_alloc(256, 4);
        let desc = BufferDescriptor {
            port_ordinal: 0,
            channel_count: 1,
            channel_layout: 1,
            sample_format: 1,
            data_ptr: audio,
            data_len_bytes: 256,
        };
        let process = |d: BufferDescriptor| {
            let table = upload(&d.encode());
            let p = upload(
                &ProcessRequest {
                    instrument_handle: h,
                    block_start_frame: 0,
                    frame_count: 64,
                    event_table_ptr: 0,
                    event_count: 0,
                    input_buffer_table_ptr: 0,
                    input_port_count: 0,
                    output_buffer_table_ptr: table,
                    output_port_count: 1,
                }
                .encode(),
            );
            let code = functone_v2_process(p, 64);
            assert_eq!(functone_dealloc(p, 64, 8), 0);
            assert_eq!(functone_dealloc(table, 24, 8), 0);
            code
        };
        for ptr in [audio + 1, audio + 4, u32::MAX - 3, req] {
            assert_eq!(
                process(BufferDescriptor {
                    data_ptr: ptr,
                    ..desc
                }),
                InvalidBuffer as u32
            );
        }
        assert_eq!(process(desc), 0);
        assert_eq!(process(desc), InvalidRequest as u32);
        assert_eq!(functone_v2_reset(handle, 24), 0);
        assert_eq!(process(desc), 0);
        assert_eq!(functone_v2_instrument_destroy(handle, 24), 0);
        assert_eq!(
            functone_v2_instrument_destroy(handle, 24),
            InvalidHandle as u32
        );
        assert_eq!(process(desc), InvalidHandle as u32);
        assert!(functone_v2_instrument_create(req, 64) > h);
        assert_eq!(functone_v2_reset(handle, 24), InvalidHandle as u32);
        assert_eq!(functone_dealloc(audio, 256, 8), InvalidBuffer as u32);
        assert_eq!(functone_dealloc(audio, 256, 4), 0);
        assert_eq!(functone_dealloc(audio, 256, 4), InvalidBuffer as u32);
    }
}

#[cfg(all(test, not(target_arch = "wasm32"), feature = "external-input"))]
mod external_audio_tests {
    use super::*;
    use v2::{BufferDescriptor, CreateRequest, HandleRequest, ProcessRequest};

    fn upload(bytes: &[u8]) -> u32 {
        let ptr = functone_alloc(bytes.len() as u32, 8);
        assert_ne!(ptr, 0);
        GUEST.with_borrow_mut(|guest| {
            let allocation = guest
                .heap
                .0
                .iter_mut()
                .find(|item| item.ptr == ptr)
                .unwrap();
            allocation.bytes[allocation.padding..].copy_from_slice(bytes);
        });
        ptr
    }

    fn read(ptr: u32, len: usize) -> Vec<u8> {
        GUEST.with_borrow(|guest| {
            let allocation = guest.heap.0.iter().find(|item| item.ptr == ptr).unwrap();
            allocation.data()[..len].to_vec()
        })
    }

    #[test]
    fn audio_process_reads_distinct_input_and_writes_stateful_output() {
        assert_eq!(functone_abi_version(), v2::ABI_VERSION);
        let request = CreateRequest {
            sample_rate_hz: 48_000,
            maximum_block_frames: 4096,
            channel_count: 1,
            channel_layout: 1,
            instance_seed: 42,
            parameter_table_ptr: 0,
            parameter_count: 0,
            asset_table_ptr: 0,
            asset_count: 0,
        };
        let create_ptr = upload(&request.encode());
        let handle = functone_v2_instrument_create(create_ptr, v2::CREATE_BYTES as u32);
        assert_ne!(handle, 0);
        let mut samples = [0i32; 64];
        samples[0] = (0.1 * v2::Q4_28_SCALE) as i32;
        let input = samples
            .iter()
            .flat_map(|sample| sample.to_le_bytes())
            .collect::<Vec<_>>();
        let input_ptr = upload(&input);
        let output_ptr = upload(&vec![0u8; input.len()]);
        let input_descriptor = BufferDescriptor {
            port_ordinal: 0,
            channel_count: 1,
            channel_layout: 1,
            sample_format: 1,
            data_ptr: input_ptr,
            data_len_bytes: input.len() as u32,
        };
        let output_descriptor = BufferDescriptor {
            data_ptr: output_ptr,
            ..input_descriptor
        };
        let input_table = upload(&input_descriptor.encode());
        let output_table = upload(&output_descriptor.encode());
        let process = ProcessRequest {
            instrument_handle: handle,
            block_start_frame: 0,
            frame_count: samples.len() as u32,
            event_table_ptr: 0,
            event_count: 0,
            input_buffer_table_ptr: input_table,
            input_port_count: 1,
            output_buffer_table_ptr: output_table,
            output_port_count: 1,
        };
        let process_ptr = upload(&process.encode());
        assert_eq!(
            functone_v2_process(process_ptr, v2::PROCESS_BYTES as u32),
            Status::Ok as u32
        );
        let first_output = read(output_ptr, input.len());
        assert_eq!(
            read(input_ptr, input.len()),
            input,
            "Guest changed caller input allocation"
        );
        assert_ne!(first_output, input, "Guest returned the input as a dry mix");

        let reset = upload(
            &HandleRequest {
                instrument_handle: handle,
                flags: 0,
            }
            .encode(false),
        );
        assert_eq!(
            functone_v2_reset(reset, v2::RESET_BYTES as u32),
            Status::Ok as u32
        );
        assert_eq!(
            functone_v2_process(process_ptr, v2::PROCESS_BYTES as u32),
            Status::Ok as u32
        );
        assert_eq!(read(output_ptr, input.len()), first_output);
        let destroy = upload(
            &HandleRequest {
                instrument_handle: handle,
                flags: 0,
            }
            .encode(true),
        );
        assert_eq!(
            functone_v2_instrument_destroy(destroy, v2::DESTROY_BYTES as u32),
            Status::Ok as u32
        );
        for (ptr, len) in [
            (create_ptr, v2::CREATE_BYTES as u32),
            (input_ptr, input.len() as u32),
            (output_ptr, input.len() as u32),
            (input_table, v2::BUFFER_BYTES as u32),
            (output_table, v2::BUFFER_BYTES as u32),
            (process_ptr, v2::PROCESS_BYTES as u32),
            (reset, v2::RESET_BYTES as u32),
            (destroy, v2::DESTROY_BYTES as u32),
        ] {
            assert_eq!(functone_dealloc(ptr, len, 8), Status::Ok as u32);
        }
    }
}
