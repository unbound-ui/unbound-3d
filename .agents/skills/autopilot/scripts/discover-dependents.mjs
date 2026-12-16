#!/usr/bin/env node
/**
 * Cross-platform, zero-dependency topology scanner and DAG cascade clearance builder.
 *
 * Scans active, non-archived, non-fork repositories accessible to the authenticated
 * GitHub account (personal + all organizations), adapts to each repository's real
 * default_branch, probes .gitmodules, .pengj-templates/subrepo.toml,
 * .pengj-templates/migrations.toml, Cargo.toml, packaging/, and
 * .github/workflows/release*.yml, detects directed cycles, and outputs a
 * topologically ordered DAG cascade clearance table.
 */

import { spawnSync } from "node:child_process";
import { readFileSync, realpathSync } from "node:fs";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";

// ---------------------------------------------------------------------------
// URL & slug normalization helpers
// ---------------------------------------------------------------------------

export function normalizeRepoSlug(raw) {
  if (typeof raw !== "string") return "";
  let s = raw.trim();
  if (!s) return "";
  s = s.replace(/\.git$/i, "").replace(/\/+$/, "");
  const parts = s.split("/").filter(Boolean);
  if (parts.length !== 2) return "";
  return `${parts[0]}/${parts[1]}`;
}

export function extractRepoFromUrl(rawUrl) {
  if (typeof rawUrl !== "string") return "";
  const trimmed = rawUrl.trim();
  if (!trimmed) return "";

  // git@github.com:owner/repo.git
  const sshMatch = /^git@github\.com:([A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+?)(?:\.git)?(?:\/.*)?$/i.exec(
    trimmed
  );
  if (sshMatch) return normalizeRepoSlug(sshMatch[1]);

  // https://github.com/owner/repo(.git|/releases/...)
  const httpsMatch =
    /https?:\/\/(?:[^/@]+@)?github\.com\/([A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+?)(?:\.git)?(?:\/|$)/i.exec(
      trimmed
    );
  if (httpsMatch) return normalizeRepoSlug(httpsMatch[1]);

  // Direct owner/repo
  if (/^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/.test(trimmed)) {
    return normalizeRepoSlug(trimmed);
  }
  return "";
}

function stripTomlComment(line) {
  let inSingle = false;
  let inDouble = false;
  let escaped = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (escaped) {
      escaped = false;
      continue;
    }
    if (inDouble && ch === "\\") {
      escaped = true;
      continue;
    }
    if (!inSingle && ch === '"') inDouble = !inDouble;
    else if (!inDouble && ch === "'") inSingle = !inSingle;
    else if (!inSingle && !inDouble && ch === "#") return line.slice(0, i);
  }
  return line;
}

// ---------------------------------------------------------------------------
// Dependency file parsers
// ---------------------------------------------------------------------------

export function parseGitmodules(content, sourcePath = ".gitmodules") {
  if (typeof content !== "string" || !content.trim()) return [];
  const deps = [];
  let currentPath = "";
  let currentUrl = "";

  const flush = () => {
    if (!currentUrl) return;
    const repo = extractRepoFromUrl(currentUrl);
    if (repo) {
      deps.push({
        upstream: repo,
        kind: "submodule",
        source: sourcePath,
        detail: currentPath || undefined,
      });
    }
    currentPath = "";
    currentUrl = "";
  };

  for (const rawLine of content.replace(/\r\n/g, "\n").split("\n")) {
    const line = rawLine.trim();
    if (!line || line.startsWith("#") || line.startsWith(";")) continue;
    if (line.startsWith("[submodule")) {
      flush();
      continue;
    }
    const pathMatch = /^path\s*=\s*(.+)$/.exec(line);
    if (pathMatch) currentPath = pathMatch[1].trim();
    const urlMatch = /^url\s*=\s*(.+)$/.exec(line);
    if (urlMatch) currentUrl = urlMatch[1].trim();
  }
  flush();
  return deps;
}

export function parseSubrepoToml(content, sourcePath = ".pengj-templates/subrepo.toml") {
  if (typeof content !== "string" || !content.trim()) return [];
  const deps = [];
  let inEntry = false;
  let repoVal = "";
  let urlVal = "";
  let pathVal = "";

  const flush = () => {
    const repo = extractRepoFromUrl(repoVal || urlVal);
    if (repo) {
      deps.push({
        upstream: repo,
        kind: "submodule",
        source: sourcePath,
        detail: pathVal || undefined,
      });
    }
    repoVal = "";
    urlVal = "";
    pathVal = "";
  };

  for (const rawLine of content.replace(/\r\n/g, "\n").split("\n")) {
    const line = stripTomlComment(rawLine).trim();
    if (!line) continue;
    if (/^\[\[?(?:subrepo|subrepos)(?:\.[^\]]+)?\]\]?$/.test(line)) {
      if (inEntry) flush();
      inEntry = true;
      continue;
    }
    if (line.startsWith("[")) {
      if (inEntry) flush();
      inEntry = false;
      continue;
    }
    if (!inEntry) continue;
    const eq = line.indexOf("=");
    if (eq === -1) continue;
    const key = line.slice(0, eq).trim();
    const val = line
      .slice(eq + 1)
      .trim()
      .replace(/^["']|["']$/g, "");
    if (key === "repo") repoVal = val;
    else if (key === "url" || key === "remote") urlVal = val;
    else if (key === "path" || key === "dir") pathVal = val;
  }
  if (inEntry) flush();
  return deps;
}

export function parseMigrationsTomlRefs(content, sourcePath = ".pengj-templates/migrations.toml") {
  if (typeof content !== "string" || !content.trim()) return [];
  const deps = [];
  let inEntry = false;
  let entry = {};

  const flush = () => {
    const repo = extractRepoFromUrl(entry.repo || "");
    if (repo) {
      deps.push({
        upstream: repo,
        kind: entry.kind || "submodule",
        source: sourcePath,
        watermark: entry.last_migrated_ref || "",
        detail: entry.path || entry.manifest_path || entry.file || undefined,
      });
    }
    entry = {};
  };

  for (const rawLine of content.replace(/\r\n/g, "\n").split("\n")) {
    const line = stripTomlComment(rawLine).trim();
    if (!line) continue;
    if (line === "[[upstream]]") {
      if (inEntry) flush();
      inEntry = true;
      continue;
    }
    if (line.startsWith("[")) {
      if (inEntry) flush();
      inEntry = false;
      continue;
    }
    if (!inEntry) continue;
    const eq = line.indexOf("=");
    if (eq === -1) continue;
    const key = line.slice(0, eq).trim();
    const val = line
      .slice(eq + 1)
      .trim()
      .replace(/^["']|["']$/g, "");
    entry[key] = val;
  }
  if (inEntry) flush();
  return deps;
}

export function parseCargoTomlGitDeps(content, sourcePath = "Cargo.toml") {
  if (typeof content !== "string" || !content.trim()) return [];
  const deps = [];
  const lines = content.replace(/\r\n/g, "\n").split("\n");

  let inDepSection = false;
  let sectionGit = "";
  let sectionRef = "";

  const flushSection = () => {
    if (!inDepSection || !sectionGit) return;
    const repo = extractRepoFromUrl(sectionGit);
    if (repo) {
      deps.push({
        upstream: repo,
        kind: "cargo-git",
        source: sourcePath,
        ref: sectionRef || undefined,
      });
    }
    sectionGit = "";
    sectionRef = "";
  };

  for (const rawLine of lines) {
    const line = stripTomlComment(rawLine).trim();
    if (!line) continue;

    const secMatch = /^\[([^\]]+)\]$/.exec(line);
    if (secMatch) {
      flushSection();
      const header = secMatch[1].trim();
      inDepSection = header.includes("dependencies.");
      continue;
    }

    if (inDepSection) {
      const gm = /^git\s*=\s*["']([^"']+)["']/.exec(line);
      if (gm) sectionGit = gm[1];
      const rm = /^(?:rev|tag|branch)\s*=\s*["']([^"']+)["']/.exec(line);
      if (rm && !sectionRef) sectionRef = rm[1];
      continue;
    }

    // Inline table syntax: foo = { git = "https://github.com/owner/repo", rev = "..." }
    const inlineGit = /git\s*=\s*["']([^"']+)["']/.exec(line);
    if (inlineGit) {
      const repo = extractRepoFromUrl(inlineGit[1]);
      if (repo) {
        const refMatch = /(?:rev|tag|branch)\s*=\s*["']([^"']+)["']/.exec(line);
        deps.push({
          upstream: repo,
          kind: "cargo-git",
          source: sourcePath,
          ref: refMatch ? refMatch[1] : undefined,
        });
      }
    }
  }
  flushSection();
  return deps;
}

export function parseReleasePinRefs(content, sourcePath, selfRepo = "") {
  if (typeof content !== "string" || !content.trim()) return [];
  const deps = [];
  const seen = new Set();
  const selfLower = String(selfRepo || "").toLowerCase();

  const add = (repoSlug, ref) => {
    const norm = normalizeRepoSlug(repoSlug);
    if (!norm) return;
    if (selfLower && norm.toLowerCase() === selfLower) return;
    const key = `${norm.toLowerCase()}::${ref || ""}`;
    if (seen.has(key)) return;
    seen.add(key);
    deps.push({
      upstream: norm,
      kind: "release-pin",
      source: sourcePath,
      ref: ref || undefined,
    });
  };

  // 1. https://github.com/<owner>/<repo>/releases/download/<tag>/...
  const dlRe =
    /https?:\/\/github\.com\/([A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+)\/releases\/download\/([^/\s"'`]+)/gi;
  let m;
  while ((m = dlRe.exec(content)) !== null) {
    add(m[1], m[2]);
  }

  // 2. api.github.com/repos/<owner>/<repo>/releases...
  const apiRe =
    /api\.github\.com\/repos\/([A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+)\/releases(?:\/tags\/([^/\s"'`]+))?/gi;
  while ((m = apiRe.exec(content)) !== null) {
    add(m[1], m[2] || "");
  }

  // 3. gh release download [tag] -R/--repo <owner>/<repo>
  const ghReleaseRe =
    /gh\s+release\s+download\s+(?:([^\s-][^\s]*)\s+)?[^\n]*?(?:-R|--repo)\s+["']?([A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+)["']?/gi;
  while ((m = ghReleaseRe.exec(content)) !== null) {
    add(m[2], m[1] || "");
  }

  // 4. Environment/config key like INSTALLER_REPO / UPDATER_REPO / RELEASE_REPO: owner/repo
  const envRepoRe =
    /(?:INSTALLER|UPDATER|RELEASE|UPSTREAM)_[A-Z0-9_]*REPO\s*[:=]\s*["']?([A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+)["']?/gi;
  while ((m = envRepoRe.exec(content)) !== null) {
    add(m[1], "");
  }

  return deps;
}

export const TEMPLATES_UPSTREAM_REPO = "pengjiaxusz/pengj-templates";
export const GH_MAX_BUFFER = 50 * 1024 * 1024;

export function parseTemplateManifest(content, source = ".pengj-templates/manifest.json") {
  if (typeof content !== "string" || !content.trim()) return [];
  try {
    const parsed = JSON.parse(content);
    if (!parsed || typeof parsed !== "object") return [];
    const isPengjTemplates =
      parsed.tool === "pengj-templates" ||
      (Array.isArray(parsed.layers) && parsed.layers.length > 0);
    if (!isPengjTemplates) return [];
    return [
      {
        upstream: TEMPLATES_UPSTREAM_REPO,
        kind: "template",
        source,
        ref: typeof parsed.version === "string" ? parsed.version : "",
      },
    ];
  } catch {
    return [];
  }
}

export function isCiWorkerRepo(fullName) {
  const slug = normalizeRepoSlug(fullName);
  if (!slug) return false;
  const repoName = slug.split("/")[1] || "";
  return /^ci-worker/i.test(repoName);
}

export function extractDependenciesFromFiles(repoName, filesMap) {
  const findings = [];
  if (!filesMap || typeof filesMap !== "object") return findings;

  for (const [rawPath, content] of Object.entries(filesMap)) {
    if (typeof content !== "string") continue;
    const p = rawPath.replace(/\\/g, "/").replace(/^\.\//, "");
    if (p === ".pengj-templates/manifest.json") {
      findings.push(...parseTemplateManifest(content, p));
    } else if (p === ".gitmodules") {
      findings.push(...parseGitmodules(content, p));
    } else if (p === ".pengj-templates/subrepo.toml") {
      findings.push(...parseSubrepoToml(content, p));
    } else if (p === ".pengj-templates/migrations.toml") {
      findings.push(...parseMigrationsTomlRefs(content, p));
    } else if (p === "Cargo.toml" || p.endsWith("/Cargo.toml")) {
      findings.push(...parseCargoTomlGitDeps(content, p));
    } else if (
      p.startsWith("packaging/") ||
      /^\.github\/workflows\/release[^/]*\.ya?ml$/i.test(p)
    ) {
      findings.push(...parseReleasePinRefs(content, p, repoName));
    }
  }

  return findings.filter(
    (f) => f.upstream && f.upstream.toLowerCase() !== String(repoName || "").toLowerCase()
  );
}

// ---------------------------------------------------------------------------
// Active repo filtering & graph construction
// ---------------------------------------------------------------------------

export function filterActiveRepos(
  repos,
  { includeArchived = false, includeForks = false, includeCiWorkers = false } = {}
) {
  const seen = new Set();
  const out = [];
  for (const r of repos || []) {
    const fullName = normalizeRepoSlug(r.full_name || r.name || "");
    if (!fullName) continue;
    const key = fullName.toLowerCase();
    if (seen.has(key)) continue;
    if (!includeArchived && r.archived) continue;
    if (!includeForks && r.fork) continue;
    if (!includeCiWorkers && isCiWorkerRepo(fullName)) continue;
    if (r.disabled) continue;
    seen.add(key);
    out.push({
      full_name: fullName,
      default_branch: r.default_branch || r.defaultBranch || "main",
      archived: Boolean(r.archived),
      fork: Boolean(r.fork),
      files: r.files || {},
    });
  }
  out.sort((a, b) => a.full_name.localeCompare(b.full_name));
  return out;
}

export function buildDependencyGraph(repos) {
  const repoMap = new Map();
  for (const r of repos) {
    repoMap.set(r.full_name.toLowerCase(), {
      repo: r.full_name,
      default_branch: r.default_branch,
      has_migrations_toml: Boolean(
        r.files && Object.prototype.hasOwnProperty.call(r.files, ".pengj-templates/migrations.toml")
      ),
      watermarks: {},
    });
  }

  // Edge key: upstreamLower -> downstreamLower
  const edgeMap = new Map();

  for (const r of repos) {
    const downstream = r.full_name;
    const rawDeps = extractDependenciesFromFiles(downstream, r.files);
    const meta = repoMap.get(downstream.toLowerCase());

    for (const d of rawDeps) {
      const upstreamCanonical =
        repoMap.get(d.upstream.toLowerCase())?.repo || d.upstream;
      if (d.source === ".pengj-templates/migrations.toml" && d.watermark) {
        meta.watermarks[upstreamCanonical] = d.watermark;
      }

      const key = `${upstreamCanonical.toLowerCase()}->${downstream.toLowerCase()}`;
      if (!edgeMap.has(key)) {
        edgeMap.set(key, {
          upstream: upstreamCanonical,
          downstream,
          kinds: new Set(),
          sources: new Set(),
          refs: new Set(),
        });
      }
      const edge = edgeMap.get(key);
      if (d.kind) edge.kinds.add(d.kind);
      if (d.source) edge.sources.add(d.source);
      if (d.ref) edge.refs.add(d.ref);
    }
  }

  const edges = Array.from(edgeMap.values())
    .map((e) => ({
      upstream: e.upstream,
      downstream: e.downstream,
      kinds: Array.from(e.kinds).sort(),
      sources: Array.from(e.sources).sort(),
      refs: Array.from(e.refs).sort(),
    }))
    .sort((a, b) =>
      a.upstream === b.upstream
        ? a.downstream.localeCompare(b.downstream)
        : a.upstream.localeCompare(b.upstream)
    );

  return { nodes: repoMap, edges };
}

// ---------------------------------------------------------------------------
// Cycle detection, cycle breaking & topological DAG sorting
// ---------------------------------------------------------------------------

function isPureReleasePinEdge(edge) {
  return edge.kinds.length > 0 && edge.kinds.every((k) => k === "release-pin");
}

function chooseEdgeToBreak(cycleNodes, edgeLookup) {
  const cycleEdges = [];
  for (let i = 0; i < cycleNodes.length; i++) {
    const u = cycleNodes[i];
    const v = cycleNodes[(i + 1) % cycleNodes.length];
    const e = edgeLookup.get(`${u.toLowerCase()}->${v.toLowerCase()}`);
    if (e) cycleEdges.push(e);
  }
  if (cycleEdges.length === 0) return null;

  // Prefer breaking pure release-pin (packaging/binary) edge first.
  const releaseEdges = cycleEdges.filter(isPureReleasePinEdge);
  if (releaseEdges.length > 0) {
    releaseEdges.sort((a, b) =>
      a.upstream === b.upstream
        ? a.downstream.localeCompare(b.downstream)
        : a.upstream.localeCompare(b.upstream)
    );
    return releaseEdges[0];
  }

  // Fallback: deterministic lexicographical tie-breaker.
  cycleEdges.sort((a, b) =>
    a.upstream === b.upstream
      ? a.downstream.localeCompare(b.downstream)
      : a.upstream.localeCompare(b.upstream)
  );
  return cycleEdges[0];
}

export function detectCyclesAndBreak(edges) {
  const edgeLookup = new Map();
  const activeEdges = edges.map((e) => ({ ...e }));
  for (const e of activeEdges) {
    edgeLookup.set(`${e.upstream.toLowerCase()}->${e.downstream.toLowerCase()}`, e);
  }

  const brokenKeys = new Set();
  const cycles = [];

  while (true) {
    const adj = new Map();
    const allNodes = new Set();
    for (const e of activeEdges) {
      const key = `${e.upstream.toLowerCase()}->${e.downstream.toLowerCase()}`;
      if (brokenKeys.has(key)) continue;
      allNodes.add(e.upstream);
      allNodes.add(e.downstream);
      if (!adj.has(e.upstream)) adj.set(e.upstream, []);
      adj.get(e.upstream).push(e.downstream);
    }
    for (const list of adj.values()) list.sort();

    const state = new Map(); // 0=unvisited, 1=visiting, 2=done
    const stack = [];
    let foundCycle = null;

    const dfs = (u) => {
      state.set(u, 1);
      stack.push(u);
      for (const v of adj.get(u) || []) {
        const st = state.get(v) || 0;
        if (st === 1) {
          const idx = stack.indexOf(v);
          foundCycle = stack.slice(idx);
          return true;
        }
        if (st === 0 && dfs(v)) return true;
      }
      stack.pop();
      state.set(u, 2);
      return false;
    };

    const sortedNodes = Array.from(allNodes).sort();
    for (const n of sortedNodes) {
      if ((state.get(n) || 0) === 0) {
        if (dfs(n)) break;
      }
    }

    if (!foundCycle) break;

    const breakEdge = chooseEdgeToBreak(foundCycle, edgeLookup);
    if (!breakEdge) break;

    const breakKey = `${breakEdge.upstream.toLowerCase()}->${breakEdge.downstream.toLowerCase()}`;
    brokenKeys.add(breakKey);
    cycles.push({
      nodes: [...foundCycle, foundCycle[0]],
      broken_edge: {
        upstream: breakEdge.upstream,
        downstream: breakEdge.downstream,
        kinds: breakEdge.kinds,
      },
      break_hint: isPureReleasePinEdge(breakEdge)
        ? `Upgrade source-dependent repo first, then update ${breakEdge.downstream} (${breakEdge.kinds.join(",")}) with [skip-migration: packaging/release-pin only] to terminate cascade.`
        : `Break cycle on ${breakEdge.upstream} -> ${breakEdge.downstream} explicitly and document with [skip-migration: cycle-break].`,
    });
  }

  const acyclicEdges = activeEdges.filter(
    (e) => !brokenKeys.has(`${e.upstream.toLowerCase()}->${e.downstream.toLowerCase()}`)
  );
  return { cycles, acyclicEdges, brokenKeys };
}

export function computeTopologicalWaves(nodeList, acyclicEdges) {
  const nodes = Array.from(new Set(nodeList)).sort();
  const inDegree = new Map();
  const adj = new Map();
  for (const n of nodes) {
    inDegree.set(n, 0);
    adj.set(n, []);
  }
  for (const e of acyclicEdges) {
    if (!inDegree.has(e.upstream) || !inDegree.has(e.downstream)) continue;
    adj.get(e.upstream).push(e.downstream);
    inDegree.set(e.downstream, inDegree.get(e.downstream) + 1);
  }
  for (const list of adj.values()) list.sort();

  const waves = [];
  const topoOrder = [];
  let current = nodes.filter((n) => inDegree.get(n) === 0).sort();

  while (current.length > 0) {
    waves.push(current);
    topoOrder.push(...current);
    const next = [];
    for (const u of current) {
      for (const v of adj.get(u) || []) {
        const deg = inDegree.get(v) - 1;
        inDegree.set(v, deg);
        if (deg === 0) next.push(v);
      }
    }
    next.sort();
    current = next;
  }

  return { waves, topoOrder };
}

export function buildCascadeClearance(repos, { upstreams = [] } = {}) {
  const { nodes, edges } = buildDependencyGraph(repos);

  // If upstream filter is specified, extract reachable downstream subgraph.
  let subNodes;
  let subEdges;
  const normalizedFilter = upstreams.map(normalizeRepoSlug).filter(Boolean);

  if (normalizedFilter.length > 0) {
    const reachable = new Set();
    const queue = [];
    for (const u of normalizedFilter) {
      const canonical = nodes.get(u.toLowerCase())?.repo || u;
      if (!reachable.has(canonical)) {
        reachable.add(canonical);
        queue.push(canonical);
      }
    }
    while (queue.length > 0) {
      const cur = queue.shift();
      for (const e of edges) {
        if (e.upstream.toLowerCase() === cur.toLowerCase()) {
          if (!reachable.has(e.downstream)) {
            reachable.add(e.downstream);
            queue.push(e.downstream);
          }
        }
      }
    }
    subNodes = Array.from(reachable);
    subEdges = edges.filter(
      (e) => reachable.has(e.upstream) && reachable.has(e.downstream)
    );
  } else {
    const all = new Set(Array.from(nodes.values()).map((n) => n.repo));
    for (const e of edges) {
      all.add(e.upstream);
      all.add(e.downstream);
    }
    subNodes = Array.from(all);
    subEdges = edges;
  }

  const { cycles, acyclicEdges, brokenKeys } = detectCyclesAndBreak(subEdges);
  const { waves, topoOrder } = computeTopologicalWaves(subNodes, acyclicEdges);

  const waveOf = new Map();
  waves.forEach((w, idx) => {
    for (const r of w) waveOf.set(r, idx);
  });

  const incomingByRepo = new Map();
  for (const e of subEdges) {
    if (!incomingByRepo.has(e.downstream)) incomingByRepo.set(e.downstream, []);
    incomingByRepo.get(e.downstream).push({
      upstream: e.upstream,
      kinds: e.kinds,
      sources: e.sources,
      cycle_broken: brokenKeys.has(
        `${e.upstream.toLowerCase()}->${e.downstream.toLowerCase()}`
      ),
    });
  }

  const filterSetLower = new Set(normalizedFilter.map((u) => u.toLowerCase()));
  const clearanceTable = topoOrder.map((repoName) => {
    const info = nodes.get(repoName.toLowerCase()) || {
      repo: repoName,
      default_branch: "unknown",
      has_migrations_toml: false,
      watermarks: {},
    };
    const deps = incomingByRepo.get(repoName) || [];
    const kinds = Array.from(new Set(deps.flatMap((d) => d.kinds))).sort();
    const isRootUpstream = filterSetLower.has(repoName.toLowerCase());
    return {
      wave: waveOf.get(repoName) ?? 0,
      repo: repoName,
      default_branch: info.default_branch,
      role: isRootUpstream ? "upstream" : deps.length > 0 ? "downstream" : "standalone",
      depends_on: deps.map((d) => d.upstream),
      kinds,
      has_migrations_toml: info.has_migrations_toml,
      watermarks: info.watermarks,
      cycle_broken_inputs: deps.filter((d) => d.cycle_broken).map((d) => d.upstream),
      status: isRootUpstream ? "UPSTREAM" : "PENDING",
    };
  });

  return {
    upstream_filter: normalizedFilter,
    scanned_repos: repos.length,
    edges: subEdges,
    cycles,
    topo_order: topoOrder,
    waves,
    clearance_table: clearanceTable,
  };
}

export function formatClearanceMarkdown(result) {
  const lines = [];
  lines.push("# DAG Cascade Clearance Table");
  lines.push("");
  if (result.upstream_filter.length > 0) {
    lines.push(`- Upstream filter: ${result.upstream_filter.map((u) => `\`${u}\``).join(", ")}`);
  }
  lines.push(
    `- Scanned active repos: ${result.scanned_repos} | Dependency edges: ${result.edges.length} | Detected cycles: ${result.cycles.length}`
  );
  lines.push("");

  if (result.cycles.length > 0) {
    lines.push("## Directed Cycles & Break Order");
    lines.push("");
    for (const c of result.cycles) {
      lines.push(`- Cycle: \`${c.nodes.join(" -> ")}\``);
      lines.push(
        `  - Broken edge: \`${c.broken_edge.upstream} -> ${c.broken_edge.downstream}\` (${c.broken_edge.kinds.join(", ")})`
      );
      lines.push(`  - Action: ${c.break_hint}`);
    }
    lines.push("");
  }

  lines.push("| Wave | Repo | Default Branch | Depends On | Kind(s) | migrations.toml | Status |");
  lines.push("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |");
  for (const row of result.clearance_table) {
    const deps = row.depends_on.length > 0 ? row.depends_on.join(", ") : "-";
    const kinds = row.kinds.length > 0 ? row.kinds.join(", ") : "-";
    const mig = row.has_migrations_toml ? "yes" : "no";
    lines.push(
      `| Wave ${row.wave} | ${row.repo} | \`${row.default_branch}\` | ${deps} | ${kinds} | ${mig} | ${row.status} |`
    );
  }

  return lines.join("\n") + "\n";
}

// ---------------------------------------------------------------------------
// Live GitHub API discovery via gh CLI
// ---------------------------------------------------------------------------

export function parseGhJsonOutput(stdout, { flattenPages = false } = {}) {
  const raw = String(stdout || "").trim();
  if (!raw) return flattenPages ? [] : null;
  const parsed = JSON.parse(raw);
  if (flattenPages && Array.isArray(parsed)) {
    return parsed.every((page) => Array.isArray(page)) ? parsed.flat() : parsed;
  }
  return parsed;
}

function runGhJson(args, { flattenPages = false } = {}) {
  const res = spawnSync("gh", args, {
    encoding: "utf8",
    maxBuffer: GH_MAX_BUFFER,
    stdio: ["ignore", "pipe", "pipe"],
  });
  if (res.error) {
    throw new Error(`gh ${args.join(" ")} failed: ${res.error.message}`);
  }
  if (res.status !== 0) {
    throw new Error(`gh ${args.join(" ")} failed: ${(res.stderr || "").trim()}`);
  }
  return parseGhJsonOutput(res.stdout, { flattenPages });
}

function fetchFileAtBranch(repo, path, branch) {
  try {
    const obj = runGhJson([
      "api",
      `repos/${repo}/contents/${path}?ref=${encodeURIComponent(branch)}`,
    ]);
    if (obj?.encoding === "base64" && typeof obj.content === "string") {
      return Buffer.from(obj.content.replace(/\n/g, ""), "base64").toString("utf8");
    }
    return null;
  } catch {
    return null;
  }
}

function listTreePaths(repo, branch) {
  try {
    const tree = runGhJson([
      "api",
      `repos/${repo}/git/trees/${encodeURIComponent(branch)}?recursive=1`,
    ]);
    return (tree?.tree || [])
      .filter((item) => item.type === "blob" && typeof item.path === "string")
      .map((item) => item.path);
  } catch {
    return [];
  }
}

function discoverLiveRepos({ allowlist = [], includeArchived = false } = {}) {
  let rawRepos = [];
  if (allowlist.length > 0) {
    for (const slug of allowlist) {
      try {
        const meta = runGhJson(["api", `repos/${slug}`]);
        if (meta) rawRepos.push(meta);
      } catch {
        // Skip inaccessible repos.
      }
    }
  } else {
    const userRepos = runGhJson(
      [
        "api",
        "--paginate",
        "--slurp",
        "user/repos?affiliation=owner,organization_member&per_page=100",
      ],
      { flattenPages: true }
    );
    if (Array.isArray(userRepos)) rawRepos.push(...userRepos);

    try {
      const orgs = runGhJson(["api", "--paginate", "--slurp", "user/orgs?per_page=100"], {
        flattenPages: true,
      });
      for (const org of orgs || []) {
        if (!org?.login) continue;
        try {
          const orgRepos = runGhJson(
            ["api", "--paginate", "--slurp", `orgs/${org.login}/repos?per_page=100`],
            { flattenPages: true }
          );
          if (Array.isArray(orgRepos)) rawRepos.push(...orgRepos);
        } catch {
          // Ignore orgs without repo read permission.
        }
      }
    } catch {
      // Ignore if org listing is unavailable.
    }
  }

  const active = filterActiveRepos(rawRepos, {
    includeArchived,
    includeCiWorkers: allowlist.length > 0,
  });
  for (const repo of active) {
    const allPaths = listTreePaths(repo.full_name, repo.default_branch);
    const probePaths = allPaths.filter(
      (p) =>
        p === ".pengj-templates/manifest.json" ||
        p === ".gitmodules" ||
        p === ".pengj-templates/subrepo.toml" ||
        p === ".pengj-templates/migrations.toml" ||
        p === "Cargo.toml" ||
        p.endsWith("/Cargo.toml") ||
        p.startsWith("packaging/") ||
        /^\.github\/workflows\/release[^/]*\.ya?ml$/i.test(p)
    );
    const files = {};
    for (const p of probePaths) {
      const content = fetchFileAtBranch(repo.full_name, p, repo.default_branch);
      if (content !== null) files[p] = content;
    }
    repo.files = files;
  }
  return active;
}

// ---------------------------------------------------------------------------
// CLI entry
// ---------------------------------------------------------------------------

export function parseCliArgs(argv) {
  const args = {
    upstreams: [],
    repos: [],
    fixtures: "",
    format: "markdown",
    includeArchived: false,
    help: false,
  };

  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "-h" || a === "--help") {
      args.help = true;
    } else if (a === "--json") {
      args.format = "json";
    } else if (a === "--markdown") {
      args.format = "markdown";
    } else if (a === "--include-archived") {
      args.includeArchived = true;
    } else if (a === "--upstream" && argv[i + 1]) {
      args.upstreams.push(
        ...argv[++i]
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean)
      );
    } else if (a === "--repos" && argv[i + 1]) {
      args.repos.push(
        ...argv[++i]
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean)
      );
    } else if (a === "--fixtures" && argv[i + 1]) {
      args.fixtures = argv[++i];
    }
  }

  return args;
}

function printHelp() {
  process.stdout.write(`Usage: node discover-dependents.mjs [options]

Options:
  --upstream <owner/repo>   Filter downstream cascade subgraph for one or more upstreams (comma-separated or repeatable)
  --repos <owner/repo,...>  Restrict scan to an explicit comma-separated repository list
  --fixtures <json>         Load offline repository fixture JSON instead of calling GitHub API
  --include-archived        Include archived repositories (excluded by default)
  --json                    Output structured JSON
  --markdown                Output Markdown DAG Cascade Clearance Table (default)
  -h, --help                Show this help message
`);
}

export async function main(argv = process.argv.slice(2)) {
  const args = parseCliArgs(argv);
  if (args.help) {
    printHelp();
    return;
  }

  let repos;
  if (args.fixtures) {
    const raw = JSON.parse(readFileSync(resolve(args.fixtures), "utf8"));
    const list = Array.isArray(raw) ? raw : raw.repos || [];
    repos = filterActiveRepos(list, {
      includeArchived: args.includeArchived,
      includeCiWorkers: args.repos.length > 0,
    });
    if (args.repos.length > 0) {
      const allow = new Set(args.repos.map((r) => normalizeRepoSlug(r).toLowerCase()));
      repos = repos.filter((r) => allow.has(r.full_name.toLowerCase()));
    }
  } else {
    repos = discoverLiveRepos({
      allowlist: args.repos,
      includeArchived: args.includeArchived,
    });
  }

  const result = buildCascadeClearance(repos, { upstreams: args.upstreams });
  if (args.format === "json") {
    console.log(JSON.stringify(result, null, 2));
  } else {
    process.stdout.write(formatClearanceMarkdown(result));
  }
}

function isDirectEntry() {
  if (!process.argv[1]) return false;
  try {
    return realpathSync(fileURLToPath(import.meta.url)) === realpathSync(resolve(process.argv[1]));
  } catch {
    return false;
  }
}

if (isDirectEntry()) {
  main().catch((err) => {
    console.error(`[discover-dependents] ${err.message}`);
    process.exitCode = 1;
  });
}