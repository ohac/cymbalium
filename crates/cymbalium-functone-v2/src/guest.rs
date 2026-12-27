//! All Host spans must belong to live Guest allocations. No raw pointer
//! dereference or slice over Rust's stack, static data or engine heap.
use super::*;
use functone_plugin_sdk::{self as sdk, GuestMemory, SdkError};
use std::cell::RefCell;
use v2::{
    ProcessRequest,
    Status::{
        InvalidBuffer, InvalidHandle, InvalidRequest, PluginError, ResourceLimit, Unsupported,
    },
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

#[cfg(all(test, not(target_arch = "wasm32")))]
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
