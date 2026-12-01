import { execFileSync } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { readFileSync, statSync } from 'node:fs';

const root = new URL('../../', import.meta.url);
const listFile = '.github/url-check/urls.txt';

function readPaths(base) {
  const baseHasList = base && execFileSync('git', [
    'ls-tree', '--name-only', '--end-of-options', base, '--', listFile,
  ], { encoding: 'utf8' }).trim();
  const list = baseHasList
    ? execFileSync('git', ['show', '--end-of-options', `${base}:${listFile}`], { encoding: 'utf8' })
    : readFileSync(new URL(listFile, root), 'utf8');
  const paths = list.split('\n').map(line => line.trim()).filter(line => line && !line.startsWith('#'));
  if (!paths.length) throw new Error('Empty URL list');
  return paths;
}

function checkProtectedDiff(base) {
  const listedUrls = new Map(readPaths(base).map(path => [
    path.slice(1) + (path.endsWith('/') ? 'index.html' : ''), path,
  ]));
  const changes = execFileSync('git', [
    'diff', '--name-status', '-M', '-z', '--diff-filter=DR',
    '--end-of-options', `${base}...HEAD`, '--',
  ], { encoding: 'utf8' }).split('\0');

  // With -z, a deletion has one path and a rename has a source and destination.
  for (let i = 0; i < changes.length - 1;) {
    const status = changes[i++];
    const source = changes[i++];
    if (status.startsWith('R')) i++;
    // Only files behind a listed URL matter; hashed asset renames in a republish pass.
    if (listedUrls.has(source)) {
      console.error(`FAIL ${status} ${source} (listed URL ${listedUrls.get(source)})`);
      process.exitCode = 1;
    }
  }
  if (!process.exitCode) console.log('Listed URL files passed the diff check.');
}

async function checkUrl(base, path, cacheKey) {
  let status;
  try {
    const url = new URL(path, base);
    if (cacheKey) {
      url.searchParams.set('url-check', cacheKey);
    } else if (url.pathname.endsWith('/')) {
      const index = `${url.pathname}index.html`;
      if (!statSync(new URL(`.${index}`, root), { throwIfNoEntry: false })?.isFile()) {
        console.error(`FAIL ${path} requires ${index}`);
        return false;
      }
    }
    const response = await fetch(url, {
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
  const paths = readPaths();
  const local = ['127.0.0.1', 'localhost', '[::1]'].includes(base.hostname);
  const cacheKey = local ? null : randomUUID();
  let passed = 0;
  const concurrency = 6;
  for (let i = 0; i < paths.length; i += concurrency) {
    const batch = paths.slice(i, i + concurrency);
    const results = await Promise.all(batch.map(path => checkUrl(base, path, cacheKey)));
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
