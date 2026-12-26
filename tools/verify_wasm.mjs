#!/usr/bin/env node
// Minimal zero-dependency Node.js WebAssembly verifier for cymbalium-wasm-harness.
// Executes in-memory preset/CMYM/(CMYN) loading and block-based f32 rendering inside
// real WebAssembly (both Scalar and SIMD128 builds).

import fs from "node:fs";
import path from "node:path";
import { performance } from "node:perf_hooks";

function writeBytes(exports, buf) {
  const ptr = exports.wasm_alloc(buf.length);
  new Uint8Array(exports.memory.buffer, ptr, buf.length).set(buf);
  return ptr;
}

function readUleb128(bytes, off) {
  let result = 0;
  let shift = 0;
  while (true) {
    const b = bytes[off++];
    result |= (b & 0x7f) << shift;
    if ((b & 0x80) === 0) break;
    shift += 7;
  }
  return [result, off];
}

// Check if the WASM binary Code section (id=10) contains the SIMD128 prefix opcode (0xfd).
function countSimd128PrefixInCodeSection(wasmBytes) {
  if (wasmBytes.length < 8) return 0;
  let off = 8;
  while (off < wasmBytes.length) {
    const id = wasmBytes[off++];
    let secLen;
    [secLen, off] = readUleb128(wasmBytes, off);
    const end = off + secLen;
    if (id === 10) {
      let count = 0;
      for (let i = off; i < end; i++) {
        if (wasmBytes[i] === 0xfd) count++;
      }
      return count;
    }
    off = end;
  }
  return 0;
}

async function runCase(wasmPath, cfg) {
  const wasmBytes = fs.readFileSync(wasmPath);
  const simdPrefixCount = countSimd128PrefixInCodeSection(wasmBytes);
  const { instance } = await WebAssembly.instantiate(wasmBytes, {});
  const ex = instance.exports;

  const presetBuf = fs.readFileSync(cfg.presetJson);
  const manifestBuf = fs.readFileSync(cfg.modeManifest);
  const binBuf = fs.readFileSync(cfg.modeBin);
  const nlMBuf = cfg.nlManifest ? fs.readFileSync(cfg.nlManifest) : Buffer.alloc(0);
  const nlBBuf = cfg.nlBin ? fs.readFileSync(cfg.nlBin) : Buffer.alloc(0);

  const pPtr = writeBytes(ex, presetBuf);
  const mPtr = writeBytes(ex, manifestBuf);
  const bPtr = writeBytes(ex, binBuf);
  const nmPtr = nlMBuf.length > 0 ? writeBytes(ex, nlMBuf) : 0;
  const nbPtr = nlBBuf.length > 0 ? writeBytes(ex, nlBBuf) : 0;

  const tLoad0 = performance.now();
  const handle = ex.cym_create(
    pPtr, presetBuf.length,
    mPtr, manifestBuf.length,
    bPtr, binBuf.length,
    nmPtr, nlMBuf.length,
    nbPtr, nlBBuf.length,
    cfg.sr,
    cfg.qualityCode,
    cfg.backendCode,
    cfg.stochCode
  );
  const loadMs = performance.now() - tLoad0;

  ex.wasm_free(pPtr, presetBuf.length);
  ex.wasm_free(mPtr, manifestBuf.length);
  ex.wasm_free(bPtr, binBuf.length);
  if (nmPtr) ex.wasm_free(nmPtr, nlMBuf.length);
  if (nbPtr) ex.wasm_free(nbPtr, nlBBuf.length);

  if (!handle) {
    throw new Error(`cym_create returned null for ${cfg.name} (${wasmPath})`);
  }

  for (const ev of cfg.events) {
    const sampleOff = Math.round(ev.time_s * cfg.sr);
    const rc = ex.cym_schedule_strike(handle, sampleOff, ev.r, ev.theta, ev.v, ev.hardness);
    if (rc !== 0) throw new Error(`cym_schedule_strike failed: ${rc}`);
  }

  const totalSamples = Math.round(cfg.duration_s * cfg.sr);
  const blockSize = cfg.blockSize || 128;
  const outPtr = ex.wasm_alloc(blockSize * 4);
  const outAll = new Float32Array(totalSamples);

  const tRun0 = performance.now();
  let pos = 0;
  while (pos < totalSamples) {
    const n = Math.min(blockSize, totalSamples - pos);
    const rc = ex.cym_render_f32(handle, outPtr, n);
    if (rc !== 0) throw new Error(`cym_render_f32 failed: ${rc}`);
    outAll.set(new Float32Array(ex.memory.buffer, outPtr, n), pos);
    pos += n;
  }
  const renderMs = performance.now() - tRun0;

  const latency = ex.cym_latency_samples(handle);
  const stateBytes = ex.cym_dsp_state_bytes(handle);
  const activeModes = ex.cym_active_mode_count(handle);
  const memPages = ex.memory.buffer.byteLength / 65536;

  ex.wasm_free(outPtr, blockSize * 4);
  ex.cym_destroy(handle);

  if (cfg.outRawF32) {
    fs.mkdirSync(path.dirname(cfg.outRawF32), { recursive: true });
    fs.writeFileSync(cfg.outRawF32, Buffer.from(outAll.buffer));
  }

  let peak = 0;
  let sumSq = 0;
  let allFinite = true;
  for (let i = 0; i < outAll.length; i++) {
    const x = outAll[i];
    if (!Number.isFinite(x)) allFinite = false;
    const ax = Math.abs(x);
    if (ax > peak) peak = ax;
    sumSq += x * x;
  }
  const rms = Math.sqrt(sumSq / outAll.length);

  return {
    name: cfg.name,
    wasmBytes: wasmBytes.length,
    simdPrefixBytesInCode: simdPrefixCount,
    loadMs,
    renderMs,
    rtf: (renderMs / 1000.0) / cfg.duration_s,
    latencySamples: latency,
    dspStateBytes: stateBytes,
    activeModes,
    wasmLinearMemoryBytes: memPages * 65536,
    peak,
    rms,
    allFinite,
  };
}

async function main() {
  const args = process.argv.slice(2);
  if (args.length < 2) {
    console.error("usage: verify_wasm.mjs <wasm_path> <config_json_path>");
    process.exit(1);
  }
  const wasmPath = args[0];
  const cases = JSON.parse(fs.readFileSync(args[1], "utf8"));
  const results = [];
  for (const c of cases) {
    results.push(await runCase(wasmPath, c));
  }
  console.log(JSON.stringify(results, null, 2));
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
