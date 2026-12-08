#!/usr/bin/env node
/**
 * generate-flatpak-cargo-sources.mjs — Deterministic Flatpak offline Cargo vendor generator.
 *
 * Parses `desktop/Cargo.lock` (v4 lockfile, crates.io registry dependencies) and writes
 * `packaging/flatpak/cargo-sources.json` with verified static.crates.io archive entries,
 * `.cargo-checksum.json` metadata, and `desktop/.cargo/config.toml` for offline builds.
 *
 * Usage:
 *   node scripts/generate-flatpak-cargo-sources.mjs [--check]
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '..');
const LOCKFILE_PATH = path.join(REPO_ROOT, 'desktop', 'Cargo.lock');
const OUT_PATH = path.join(REPO_ROOT, 'packaging', 'flatpak', 'cargo-sources.json');
const CRATES_IO_SOURCE = 'registry+https://github.com/rust-lang/crates.io-index';

export function parseCargoLockPackages(lockText) {
  const packages = [];
  const blocks = lockText.split(/\r?\n(?=\[\[package\]\])/);
  for (const block of blocks) {
    if (!block.startsWith('[[package]]')) continue;
    const nameMatch = block.match(/^name\s*=\s*"([^"]+)"/m);
    const versionMatch = block.match(/^version\s*=\s*"([^"]+)"/m);
    const sourceMatch = block.match(/^source\s*=\s*"([^"]+)"/m);
    const checksumMatch = block.match(/^checksum\s*=\s*"([0-9a-f]{64})"/m);

    if (!nameMatch || !versionMatch) continue;
    const name = nameMatch[1];
    const version = versionMatch[1];
    if (!sourceMatch) {
      // Local workspace crate (interstellar-desktop)
      continue;
    }
    if (sourceMatch[1] !== CRATES_IO_SOURCE) {
      throw new Error(`Unsupported non-crates.io source in Cargo.lock for ${name}@${version}: ${sourceMatch[1]}`);
    }
    if (!checksumMatch) {
      throw new Error(`Missing SHA-256 checksum in Cargo.lock for ${name}@${version}`);
    }
    packages.push({ name, version, checksum: checksumMatch[1] });
  }
  packages.sort((a, b) => a.name.localeCompare(b.name) || a.version.localeCompare(b.version));
  return packages;
}

export function buildFlatpakCargoSources(packages) {
  const sources = [];
  for (const pkg of packages) {
    const vendorDest = `desktop/cargo/vendor/${pkg.name}-${pkg.version}`;
    sources.push({
      type: 'archive',
      'archive-type': 'tar-gzip',
      url: `https://static.crates.io/crates/${pkg.name}/${pkg.name}-${pkg.version}.crate`,
      sha256: pkg.checksum,
      dest: vendorDest,
    });
    sources.push({
      type: 'inline',
      contents: JSON.stringify({ files: {}, package: pkg.checksum }),
      dest: vendorDest,
      'dest-filename': '.cargo-checksum.json',
    });
  }
  sources.push({
    type: 'inline',
    contents: `[source.crates-io]\nreplace-with = "vendored-sources"\n\n[source.vendored-sources]\ndirectory = "cargo/vendor"\n`,
    dest: 'desktop/.cargo',
    'dest-filename': 'config.toml',
  });
  return sources;
}

function main() {
  const checkOnly = process.argv.includes('--check');
  const lockText = fs.readFileSync(LOCKFILE_PATH, 'utf8');
  const packages = parseCargoLockPackages(lockText);
  const sources = buildFlatpakCargoSources(packages);
  const rendered = `${JSON.stringify(sources, null, 2)}\n`;

  if (checkOnly) {
    if (!fs.existsSync(OUT_PATH)) {
      console.error('MISSING packaging/flatpak/cargo-sources.json');
      process.exit(1);
    }
    const existing = fs.readFileSync(OUT_PATH, 'utf8');
    if (existing !== rendered) {
      console.error('DRIFT packaging/flatpak/cargo-sources.json (run: node scripts/generate-flatpak-cargo-sources.mjs)');
      process.exit(1);
    }
    console.log(`OK packaging/flatpak/cargo-sources.json (${packages.length} crates.io archives)`);
    return;
  }

  fs.mkdirSync(path.dirname(OUT_PATH), { recursive: true });
  fs.writeFileSync(OUT_PATH, rendered, 'utf8');
  console.log(`WROTE packaging/flatpak/cargo-sources.json (${packages.length} crates.io archives, ${sources.length} sources)`);
}

const isEntrypoint =
  process.argv[1] && pathToFileURL(path.resolve(process.argv[1])).href === import.meta.url;
if (isEntrypoint) {
  main();
}
