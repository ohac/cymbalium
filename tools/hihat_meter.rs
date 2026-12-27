//! Offline diagnostic for the checked-in Hi-Hat timelines, using the same
//! Wasmtime 31 fuel configuration as Functone. No WASI or imported services.
//! Run from outputs/cy7c4b. The CLI smoke separately checks authorization,
//! parameter upload and production rendering.
#![forbid(unsafe_code)]
use functone_plugin_api::v2::*;
use serde_json::Value;
use std::{fs, time::Instant};
use wasmtime::{Config, Engine, Instance, Module, Store, StoreLimitsBuilder};

fn event(e: &Value, start: u64) -> Event {
    use EventType::*;
    let kind = match e["event_type"].as_str().unwrap() {
        "note_on" => NoteOn,
        "note_off" => NoteOff,
        "strike" => Strike,
        "pedal" => Pedal,
        "choke" => Choke,
        "reset" => Reset,
        "all_notes_off" => AllNotesOff,
        _ => panic!("unknown fixture event"),
    };
    let bits = |key: &str| e[key].as_f64().unwrap().to_bits();
    Event {
        event_type: kind,
        sample_offset: (e["absolute_frame"].as_u64().unwrap() - start) as u32,
        sequence: e["sequence"].as_u64().unwrap() as u32,
        note_id: e["note_id"].as_u64().unwrap_or(0),
        payload0: match kind {
            Pedal => bits("position"),
            Strike => bits("intensity"),
            NoteOn => bits("frequency_hz"),
            _ => 0,
        },
        payload1: if kind == NoteOn {
            bits("velocity")
        } else {
            e["ramp_frames"].as_u64().unwrap_or(0)
        },
        payload2: 0,
    }
}

fn run(module: &Module, name: &str, block: u32) -> wasmtime::Result<Vec<u8>> {
    let project: Value = serde_json::from_slice(&fs::read(format!("{name}.json"))?)?;
    let timeline = project["nodes"][0]["events"].as_array().unwrap();
    let length = project["settings"]["output_frames"].as_u64().unwrap();
    assert!(length <= 168000 && timeline.len() <= 1024);
    let limits = StoreLimitsBuilder::new()
        .memory_size(64 << 20)
        .table_elements(10000)
        .instances(1)
        .tables(1)
        .memories(1)
        .build();
    let mut store = Store::new(module.engine(), limits);
    store.limiter(|s| s);
    const CAP: u64 = 1_000_000_000;
    store.set_fuel(CAP)?;
    let guest = Instance::new(&mut store, module, &[])?;
    let memory = guest.get_memory(&mut store, "memory").unwrap();
    let alloc = guest.get_typed_func::<(u32, u32), u32>(&mut store, "functone_alloc")?;
    let free = guest.get_typed_func::<(u32, u32, u32), u32>(&mut store, "functone_dealloc")?;
    let mut total = CAP - store.get_fuel()?;
    macro_rules! call {
        ($func:expr,$args:expr) => {{
            let budget = CAP.min(1_000_000_000_000 - total);
            store.set_fuel(budget)?;
            let result = $func.call(&mut store, $args)?;
            let used = budget - store.get_fuel()?;
            total += used;
            (result, used)
        }};
    }
    let version = guest.get_typed_func::<(), u32>(&mut store, "functone_abi_version")?;
    assert_eq!(call!(version, ()).0, ABI_VERSION);
    let mut request = |name: &str| guest.get_typed_func::<(u32, u32), u32>(&mut store, name);
    let create = request("functone_v2_instrument_create")?;
    let process = request("functone_v2_process")?;
    let destroy = request("functone_v2_instrument_destroy")?;
    macro_rules! upload {
        ($data:expr,$align:expr) => {{
            let data = &$data;
            let ptr = call!(alloc, (data.len() as u32, $align)).0;
            assert_ne!(ptr, 0);
            memory.write(&mut store, ptr as usize, data)?;
            ptr
        }};
    }
    // Match Functone's single packed, eight-byte-padded UTF-8 parameter upload.
    let preset = project["nodes"][1]["parameters"][0]["value"]
        .as_str()
        .unwrap();
    assert_eq!(preset, "cy5_hihat_14_pair");
    let params = call!(alloc, (48, 8)).0;
    assert_ne!(params, 0);
    let entry = functone_plugin_api::ParameterEntryV1 {
        id_ptr: params + 24,
        id_len: 6,
        value_type: 4,
        value_ptr: params + 30,
        value_len: preset.len() as u32,
        reserved: 0,
    };
    memory.write(&mut store, params as usize, &entry.encode())?;
    memory.write(&mut store, (params + 24) as usize, b"preset")?;
    memory.write(&mut store, (params + 30) as usize, preset.as_bytes())?;
    let req = CreateRequest {
        sample_rate_hz: 48000,
        maximum_block_frames: block,
        channel_count: 1,
        channel_layout: 1,
        instance_seed: project["nodes"][1]["seed"].as_u64().unwrap(),
        parameter_table_ptr: params,
        parameter_count: 1,
        asset_table_ptr: 0,
        asset_count: 0,
    };
    let p = upload!(req.encode(), 8);
    let (handle, create_fuel) = call!(create, (p, 64));
    assert_ne!(handle, 0);
    assert_eq!(call!(free, (p, 64, 8)).0, 0);
    assert_eq!(call!(free, (params, 48, 8)).0, 0);
    let mut pcm = Vec::new();
    let mut fuel = Vec::new();
    for start in (0..length).step_by(block as usize) {
        let frames = (length - start).min(block as u64) as u32;
        let mut events: Vec<_> = timeline
            .iter()
            .filter(|e| {
                (start..start + frames as u64).contains(&e["absolute_frame"].as_u64().unwrap())
            })
            .map(|e| event(e, start))
            .collect();
        events.sort_by_key(|e| (e.sample_offset, e.sequence));
        let bytes: Vec<_> = events.iter().flat_map(|e| e.encode()).collect();
        let audio = call!(alloc, (frames * 4, 4)).0;
        let desc = upload!(
            BufferDescriptor {
                port_ordinal: 0,
                channel_count: 1,
                channel_layout: 1,
                sample_format: 1,
                data_ptr: audio,
                data_len_bytes: frames * 4
            }
            .encode(),
            8
        );
        let table = if bytes.is_empty() {
            0
        } else {
            upload!(bytes, 8)
        };
        let ptr = upload!(
            ProcessRequest {
                instrument_handle: handle,
                block_start_frame: start,
                frame_count: frames,
                event_table_ptr: table,
                event_count: events.len() as u32,
                input_buffer_table_ptr: 0,
                input_port_count: 0,
                output_buffer_table_ptr: desc,
                output_port_count: 1
            }
            .encode(),
            8
        );
        let (status, cost) = call!(process, (ptr, 64));
        assert_eq!(status, 0);
        fuel.push(cost);
        pcm.extend_from_slice(&memory.data(&store)[audio as usize..(audio + frames * 4) as usize]);
        for (ptr, len, align) in [
            (ptr, 64, 8),
            (table, bytes.len() as u32, 8),
            (desc, 24, 8),
            (audio, frames * 4, 4),
        ] {
            if ptr != 0 {
                assert_eq!(call!(free, (ptr, len, align)).0, 0);
            }
        }
    }
    let p = upload!(
        HandleRequest {
            instrument_handle: handle,
            flags: 0
        }
        .encode(true),
        8
    );
    let (status, destroy_fuel) = call!(destroy, (p, 24));
    assert_eq!(status, 0);
    assert_eq!(call!(free, (p, 24, 8)).0, 0);
    // Unshared linear memory only grows, so its final size is its high-water mark.
    println!("{name} {block}: peak_bytes={} create={create_fuel} destroy={destroy_fuel} process_min={} max={} sum={} total={total}",memory.data_size(&store),fuel.iter().min().unwrap(),fuel.iter().max().unwrap(),fuel.iter().sum::<u64>());
    if name == "hihat" {
        println!("process calls: {fuel:?}");
    }
    Ok(pcm)
}

fn main() -> wasmtime::Result<()> {
    let engine = Engine::new(Config::new().consume_fuel(true))?;
    let wasm = fs::read("bundle/module.wasm")?;
    assert!(wasm.len() <= 32 << 20);
    let start = Instant::now();
    let module = Module::new(&engine, wasm)?;
    println!("compile {:?}", start.elapsed());
    assert_eq!(module.imports().len(), 0);
    let reference = run(&module, "partition", 4096)?;
    for block in [1, 64, 512, 2048] {
        assert_eq!(reference, run(&module, "partition", block)?);
    }
    fs::write("partition.q28", reference)?;
    for name in ["hihat", "chick"] {
        fs::write(format!("{name}.q28"), run(&module, name, 4096)?)?;
    }
    Ok(())
}
