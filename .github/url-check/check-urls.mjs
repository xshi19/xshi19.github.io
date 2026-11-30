import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';

const paths = readFileSync(new URL('./urls.txt', import.meta.url), 'utf8')
  .split('\n')
  .map(line => line.trim())
  .filter(line => line && !line.startsWith('#'));
if (!paths.length) throw new Error('Empty URL list');

function checkProtectedDiff(base) {
  const protectedFiles = new Set(paths
    .map(path => path.slice(1) + (path.endsWith('/') ? 'index.html' : ''))
    .filter(file => /^(math|incerto-wiki|normix)\//.test(file)));
  const changes = execFileSync('git', [
    'diff', '--name-status', '-M', '-z', '--diff-filter=DR',
    '--end-of-options', `${base}...HEAD`, '--',
  ], { encoding: 'utf8' }).split('\0');

  // With -z, a deletion has one path and a rename has a source and destination.
  for (let i = 0; i < changes.length - 1;) {
    const status = changes[i++];
    const source = changes[i++];
    if (status.startsWith('R')) i++;
    if (protectedFiles.has(source)) {
      console.error(`FAIL ${status} ${source}`);
      process.exitCode = 1;
    }
  }
  if (!process.exitCode) console.log('Protected entry points passed the diff check.');
}

async function checkUrl(base, path) {
  let status;
  try {
    const response = await fetch(new URL(path, base), {
      redirect: 'manual',
      signal: AbortSignal.timeout(15_000),
    });
    status = response.status;
    await response.body?.cancel();
  } catch (error) {
    status = error.cause?.code ?? error.name;
  }
  console.log(`${status === 200 ? 'PASS' : 'FAIL'} ${status} ${path}`);
  return status === 200;
}

async function checkUrls(base) {
  let passed = 0;
  const concurrency = 6;
  for (let i = 0; i < paths.length; i += concurrency) {
    const batch = paths.slice(i, i + concurrency);
    const results = await Promise.all(batch.map(path => checkUrl(base, path)));
    passed += results.filter(Boolean).length;
  }
  console.log(`${passed}/${paths.length} URLs returned 200.`);
  if (passed !== paths.length) process.exitCode = 1;
}

const args = process.argv.slice(2);
if (args.length === 2 && args[0] === '--protected-diff') {
  checkProtectedDiff(args[1]);
} else if (args.length === 1 && /^https?:\/\//.test(args[0])) {
  await checkUrls(new URL(args[0]));
} else {
  console.error('Usage: node .github/url-check/check-urls.mjs BASE_URL | --protected-diff <base-ref>');
  process.exitCode = 1;
}
