//! Clean, zero-dependency, `#![forbid(unsafe_code)]` Functone Plugin ABI v1 wire codec,
//! parameter decoder, and Q4.28 quantizer.
//!
//! Matches `functone/crates/functone-plugin-api` and `functone/crates/functone-plugin-sdk`
//! byte-for-byte without requiring a local path dependency on the sibling Functone repository.

#![forbid(unsafe_code)]

pub const ABI_VERSION_V1: u32 = 1;
pub const REQUEST_VERSION_V1: u32 = 1;
pub const CREATE_REQUEST_V1_BYTES: usize = 68;
pub const PROCESS_REQUEST_V1_BYTES: usize = 100;
pub const DESTROY_REQUEST_V1_BYTES: usize = 16;
pub const PARAMETER_ENTRY_V1_BYTES: usize = 24;
pub const MAX_PROCESS_BLOCK_FRAMES: u32 = 4096;
pub const MAX_PARAMETERS: u32 = 64;
pub const MAX_PARAMETER_ID_BYTES: u32 = 64;
pub const MAX_PARAMETER_STRING_BYTES: u32 = 4096;

pub const Q4_28_SCALE: f64 = 268_435_456.0;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum StatusV1 {
    Ok = 0,
    InvalidRequest = 1,
    Unsupported = 2,
    InvalidHandle = 3,
    InvalidBuffer = 4,
    ResourceLimit = 5,
    PluginError = 6,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VoiceContextV1 {
    pub sample_rate: u32,
    pub channel_count: u32,
    pub voice_start_frame: u64,
    pub seed: u64,
    pub frequency_hz: f64,
    pub velocity: f64,
    pub gate_frames: u64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CreateRequestV1 {
    pub context: VoiceContextV1,
    pub parameter_ptr: u32,
    pub parameter_count: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProcessRequestV1 {
    pub handle: u32,
    pub context: VoiceContextV1,
    pub start_frame: u64,
    pub frame_count: u32,
    pub input_ptr: u32,
    pub input_len_bytes: u32,
    pub output_ptr: u32,
    pub output_len_bytes: u32,
    pub parameter_ptr: u32,
    pub parameter_count: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DestroyRequestV1 {
    pub handle: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ParamValue {
    F64(f64),
    I64(i64),
    Bool(bool),
    String(String),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Param {
    pub id: String,
    pub value: ParamValue,
}

#[inline]
fn get_u32(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

#[inline]
fn get_u64(bytes: &[u8]) -> u64 {
    u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ])
}

fn check_header(bytes: &[u8], expected_size: usize) -> Result<(), StatusV1> {
    if bytes.len() != expected_size {
        return Err(StatusV1::InvalidRequest);
    }
    if get_u32(&bytes[0..4]) != ABI_VERSION_V1
        || get_u32(&bytes[4..8]) != REQUEST_VERSION_V1
        || get_u32(&bytes[8..12]) != expected_size as u32
    {
        return Err(StatusV1::InvalidRequest);
    }
    Ok(())
}

fn read_context(bytes: &[u8]) -> VoiceContextV1 {
    VoiceContextV1 {
        sample_rate: get_u32(&bytes[0..4]),
        channel_count: get_u32(&bytes[4..8]),
        voice_start_frame: get_u64(&bytes[8..16]),
        seed: get_u64(&bytes[16..24]),
        frequency_hz: f64::from_bits(get_u64(&bytes[24..32])),
        velocity: f64::from_bits(get_u64(&bytes[32..40])),
        gate_frames: get_u64(&bytes[40..48]),
    }
}

pub fn decode_create_request(bytes: &[u8]) -> Result<CreateRequestV1, StatusV1> {
    check_header(bytes, CREATE_REQUEST_V1_BYTES)?;
    Ok(CreateRequestV1 {
        context: read_context(&bytes[12..60]),
        parameter_ptr: get_u32(&bytes[60..64]),
        parameter_count: get_u32(&bytes[64..68]),
    })
}

pub fn decode_process_request(bytes: &[u8]) -> Result<ProcessRequestV1, StatusV1> {
    check_header(bytes, PROCESS_REQUEST_V1_BYTES)?;
    Ok(ProcessRequestV1 {
        handle: get_u32(&bytes[12..16]),
        context: read_context(&bytes[16..64]),
        start_frame: get_u64(&bytes[64..72]),
        frame_count: get_u32(&bytes[72..76]),
        input_ptr: get_u32(&bytes[76..80]),
        input_len_bytes: get_u32(&bytes[80..84]),
        output_ptr: get_u32(&bytes[84..88]),
        output_len_bytes: get_u32(&bytes[88..92]),
        parameter_ptr: get_u32(&bytes[92..96]),
        parameter_count: get_u32(&bytes[96..100]),
    })
}

pub fn decode_destroy_request(bytes: &[u8]) -> Result<DestroyRequestV1, StatusV1> {
    check_header(bytes, DESTROY_REQUEST_V1_BYTES)?;
    Ok(DestroyRequestV1 {
        handle: get_u32(&bytes[12..16]),
    })
}

/// Validate a checked byte span using a reader closure (avoids raw pointer aliasing inside `abi.rs`).
pub fn decode_parameters_with<F>(
    table_ptr: u32,
    count: u32,
    mut read_bytes: F,
) -> Result<Vec<Param>, StatusV1>
where
    F: FnMut(u32, u32) -> Result<Vec<u8>, StatusV1>,
{
    if count > MAX_PARAMETERS || (count == 0 && table_ptr != 0) {
        return Err(StatusV1::InvalidRequest);
    }
    if count == 0 {
        return Ok(Vec::new());
    }
    if !table_ptr.is_multiple_of(8) {
        return Err(StatusV1::InvalidRequest);
    }
    let table_len = count
        .checked_mul(PARAMETER_ENTRY_V1_BYTES as u32)
        .ok_or(StatusV1::InvalidRequest)?;
    let table_bytes = read_bytes(table_ptr, table_len)?;

    let mut out = Vec::with_capacity(count as usize);
    let mut seen_ids = std::collections::BTreeSet::new();

    for entry in table_bytes.as_chunks::<PARAMETER_ENTRY_V1_BYTES>().0 {
        let id_ptr = get_u32(&entry[0..4]);
        let id_len = get_u32(&entry[4..8]);
        let value_type = get_u32(&entry[8..12]);
        let value_ptr = get_u32(&entry[12..16]);
        let value_len = get_u32(&entry[16..20]);
        let reserved = get_u32(&entry[20..24]);

        if reserved != 0
            || id_ptr == 0
            || id_len == 0
            || id_len > MAX_PARAMETER_ID_BYTES
            || value_ptr == 0
        {
            return Err(StatusV1::InvalidRequest);
        }
        let id_raw = read_bytes(id_ptr, id_len)?;
        let id = String::from_utf8(id_raw).map_err(|_| StatusV1::InvalidRequest)?;
        if !seen_ids.insert(id.clone()) {
            return Err(StatusV1::InvalidRequest);
        }

        let value = match value_type {
            1 => {
                if !value_ptr.is_multiple_of(8) || value_len != 8 {
                    return Err(StatusV1::InvalidRequest);
                }
                let raw = read_bytes(value_ptr, 8)?;
                let v = f64::from_le_bytes(raw.try_into().map_err(|_| StatusV1::InvalidRequest)?);
                if !v.is_finite() {
                    return Err(StatusV1::InvalidRequest);
                }
                ParamValue::F64(v)
            }
            2 => {
                if !value_ptr.is_multiple_of(8) || value_len != 8 {
                    return Err(StatusV1::InvalidRequest);
                }
                let raw = read_bytes(value_ptr, 8)?;
                let v = i64::from_le_bytes(raw.try_into().map_err(|_| StatusV1::InvalidRequest)?);
                ParamValue::I64(v)
            }
            3 => {
                if value_len != 1 {
                    return Err(StatusV1::InvalidRequest);
                }
                let raw = read_bytes(value_ptr, 1)?;
                match raw[0] {
                    0 => ParamValue::Bool(false),
                    1 => ParamValue::Bool(true),
                    _ => return Err(StatusV1::InvalidRequest),
                }
            }
            4 => {
                if value_len > MAX_PARAMETER_STRING_BYTES {
                    return Err(StatusV1::InvalidRequest);
                }
                let raw = read_bytes(value_ptr, value_len)?;
                let s = String::from_utf8(raw).map_err(|_| StatusV1::InvalidRequest)?;
                ParamValue::String(s)
            }
            _ => return Err(StatusV1::InvalidRequest),
        };
        out.push(Param { id, value });
    }
    Ok(out)
}

/// Convert a finite linear sample to signed Q4.28 using exact IEEE-754 ties-to-even rounding
/// and endpoint saturation (`i32::MIN..=i32::MAX`). Rejects NaN / Infinity.
#[inline]
pub fn quantize_q4_28(value: f64) -> Result<i32, StatusV1> {
    if !value.is_finite() {
        return Err(StatusV1::PluginError);
    }
    let scaled = value * Q4_28_SCALE;
    if scaled <= i32::MIN as f64 {
        return Ok(i32::MIN);
    }
    if scaled >= i32::MAX as f64 {
        return Ok(i32::MAX);
    }
    Ok(scaled
        .round_ties_even()
        .clamp(i32::MIN as f64, i32::MAX as f64) as i32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q4_28_ties_to_even_saturation_and_non_finite_rejection() {
        assert_eq!(quantize_q4_28(0.5 / Q4_28_SCALE), Ok(0));
        assert_eq!(quantize_q4_28(1.5 / Q4_28_SCALE), Ok(2));
        assert_eq!(quantize_q4_28(-1.5 / Q4_28_SCALE), Ok(-2));
        assert_eq!(quantize_q4_28(100.0), Ok(i32::MAX));
        assert_eq!(quantize_q4_28(-100.0), Ok(i32::MIN));
        assert_eq!(quantize_q4_28(f64::NAN), Err(StatusV1::PluginError));
        assert_eq!(quantize_q4_28(f64::INFINITY), Err(StatusV1::PluginError));
    }
}
