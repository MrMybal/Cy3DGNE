import { readFile, writeFile, mkdir } from 'node:fs/promises';
import { deflateSync } from 'node:zlib';

// Re-encode the application's own P6 exports without adding image metadata.
const root = new URL('../../', import.meta.url);
const names = ['raster_input', 'cy3dgne_full', 'teacher_pt_sss'];
const frames = await Promise.all(names.map(async name => {
  const file = await readFile(new URL(`build/documentation-images/${name}.ppm`, root));
  const header = /^P6\s+(\d+)\s+(\d+)\s+255\s/.exec(file.toString('ascii', 0, 100));
  if (!header) throw new Error(`Unsupported PPM: ${name}`);
  const width = Number(header[1]), height = Number(header[2]);
  const pixels = file.subarray(header[0].length);
  if (pixels.length !== width * height * 3) throw new Error('Invalid PPM length');
  return { width, height, pixels };
}));
const { width, height } = frames[0];
if (frames.some(frame => frame.width !== width || frame.height !== height)) {
  throw new Error('Comparison dimensions differ');
}
const stride = width * frames.length * 3;
const raw = Buffer.alloc((stride + 1) * height);
for (let y = 0; y < height; y++) {
  for (let i = 0; i < frames.length; i++) {
    frames[i].pixels.copy(raw, y * (stride + 1) + 1 + i * width * 3,
      y * width * 3, (y + 1) * width * 3);
  }
}
function crc32(bytes) {
  let crc = 0xffffffff;
  for (const byte of bytes) {
    crc ^= byte;
    for (let bit = 0; bit < 8; bit++) crc = (crc >>> 1) ^ ((crc & 1) ? 0xedb88320 : 0);
  }
  return (crc ^ 0xffffffff) >>> 0;
}
function chunk(type, data) {
  const name = Buffer.from(type), size = Buffer.alloc(4), crc = Buffer.alloc(4);
  size.writeUInt32BE(data.length);
  crc.writeUInt32BE(crc32(Buffer.concat([name, data])));
  return Buffer.concat([size, name, data, crc]);
}
const ihdr = Buffer.alloc(13);
ihdr.writeUInt32BE(width * frames.length, 0);
ihdr.writeUInt32BE(height, 4);
ihdr[8] = 8; ihdr[9] = 2;
const png = Buffer.concat([Buffer.from([137,80,78,71,13,10,26,10]),
  chunk('IHDR', ihdr), chunk('IDAT', deflateSync(raw)), chunk('IEND', Buffer.alloc(0))]);
await mkdir(new URL('assets/screenshots/', root), { recursive: true });
await writeFile(new URL('assets/screenshots/demo-comparison.png', root), png);
await writeFile(new URL('../assets/demo-comparison.png', import.meta.url), png);
console.log(`Exported ${width * frames.length}x${height} application comparison.`);
