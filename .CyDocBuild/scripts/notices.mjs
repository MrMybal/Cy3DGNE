import { copyFile, mkdir } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';

const root = new URL('../', import.meta.url);
const destination = new URL('../Documentation/DocData/notices/', root);
await mkdir(destination, { recursive: true });
for (const [source, name] of [
  ['cydoc/LICENSE', 'CyDoc-LICENSE.txt'],
  ['marked/LICENSE.md', 'marked-LICENSE.txt'],
  ['prismjs/LICENSE', 'Prism-LICENSE.txt'],
  ['esbuild/LICENSE.md', 'esbuild-LICENSE.txt']
]) {
  await copyFile(fileURLToPath(new URL(`node_modules/${source}`, root)),
    fileURLToPath(new URL(name, destination)));
}
