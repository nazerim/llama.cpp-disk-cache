# Fork note: disk-backed prompt cache (upstream PR #32303)

Upstream: https://github.com/ggml-org/llama.cpp (this repo is a fork, kept for the
comparison view against `master`).

## What is in here

One local branch, `disk-cache-32303`, carrying upstream PR **#32303**
("server: implement disk cache", author `ngxson`) on top of current upstream master.

| | |
|---|---|
| base | upstream master `2881150433e3` (2026-11-28) |
| carried PR | #32303 "server: implement disk cache" (`ngxson`), head `801aec52705d`, 8 commits, merged with `--no-ff` as `a55ad3fe1` |
| PR status | open, no reviews, marks itself experimental (checked 2026-11-28) |
| local changes | the merge commit's conflict resolution, plus commit `e99ebe6eb` (see Local changes), plus this file |
| flags | `-cdisk/--cache-disk PATH` (dir must exist), `--cache-disk-max-size N` (MiB, -1 = no limit; 0 rejected); needs `--cache-ram` != 0 |

Apart from the two items under Local changes, nothing is modified, so the compare view against upstream master shows the PR commits, one merge, one local commit and this file.

### Local changes

1. **Merge commit `a55ad3fe1`, conflict resolution (3 files).** Causes: `52975342` (#32434) and `82dd9704` (#28992). Rule: keep both master's `prompt.lora` and the PR's `lora_changed`; disk lookup runs at the top of master's `load`. Read it with `git show --cc a55ad3fe1`.
2. **Commit `e99ebe6eb` "server : disk cache: keep the startup lora config with disk entries".** Disk entries get the startup lora config on load, and states whose lora differs from it are not saved (a context shift resets `lora_changed` but not `prompt.lora`). Both matter only with LoRA adapters; this deployment runs none. A follow-up commit keeps `lora_changed` across a context shift, so a prompt that went A -> B -> A is still not saved.

Known, not fixed:

* `has_better` looks at RAM only: a slot that keeps >= 50% of its prompt does not check disk.
* The disk-lookup threshold counts RAM entries of other LoRA configs.

## Why this fork exists

Stock llama.cpp has no disk tier for the prompt cache: `-cram` is RAM-only, and on overflow
entries are dropped, never spilled. Automatic disk persistence was requested upstream in
#17107 and **closed as not planned**; #20697 asks for it again and #28092 implements it.

#28092 (our previous patch, branch `disk-cache-patch`) was closed unmerged. This branch carries
the maintainer's replacement, #32303, until it merges. Branch `disk-cache-patch` (tag
`disk-cache-28092-final`) is frozen as rollback.

## Update policy

* **Master moved, PR unchanged**: `git fetch upstream master`, `git switch disk-cache-32303`, `git merge --no-ff upstream/master`, rebuild and re-check, push (fast-forward).
* **PR got new commits on top (no rewrite)**: fetch `refs/pull/32303/head` into `upstream-pr/32303`, check that the old PR head is an ancestor of it, `git merge --no-ff upstream-pr/32303`, rebuild and re-check, push.
* **PR force-pushed / rebased** [ASK]: back up the branch on origin first, compare with `range-diff`, rebuild on a side branch, review every replayed hunk of the conflict resolution, re-apply the two local fix commits (or drop it if upstream now covers the same case) and this file, push with `--force-with-lease`. If the lease fails, someone else moved the branch: stop.
* **PR merged upstream**: stop carrying. Final tag on the branch; the Windows build moves to a plain master build. No branch deletion.

## Build recipe that is known to work (Windows, RTX 3080 + RTX 5070 Ti)

```
cmake -C cuda-opts.cmake -S llama -B build-cuda -G "Ninja Multi-Config" ^
  -DGGML_CUDA=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=ON -DCMAKE_POLICY_VERSION_MINIMUM=3.5
cmake --build build-cuda --config Release --target llama-server -j 10      # ~14 min
```

`cuda-opts.cmake` (kept in this branch's build notes, not in the tree):

```
set(CMAKE_CUDA_ARCHITECTURES "86;120a" CACHE STRING "cuda archs" FORCE)
set(CMAKE_CUDA_COMPILER "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.4/bin/nvcc.exe"
    CACHE FILEPATH "nvcc" FORCE)
set(GGML_CUDA_FA_QUANTS "q4_0-q4_0;q8_0-q8_0;q8_0-q4_0;f16-f16;bf16-bf16;f8_e4m3-f8_e4m3" CACHE STRING "fa quants" FORCE)
```

`q8_0-q4_0` is not in the default list. Without it, K=q8_0 with V=q4_0 runs on a slow f16 path and logs a warning.

Four things that cost time to discover, all verified on the box described above:

* **Ninja, not the Visual Studio generator.** The VS generator routes CUDA compiles through
  MSBuild's `CUDA 13.4.targets` and fails with `The CUDA Toolkit directory '' does not exist`.
* **Pin the compiler.** Boxes with old CUDA toolkits installed make `find_package(CUDAToolkit)`
  resolve a stale one (v9.2 here), whose `host_config.h` then rejects MSVC 14.44.
* **Pin both architectures.** `native` detects one device; this host needs `86` (Ampere) *and*
  `120a` (Blackwell consumer) or the other card has no kernels. `120a` rather than `120f`, which
  trips a CMake regex bug in some versions.
* **Stage the CUDA runtime DLLs.** CUDA 13.4 keeps the x64 copies in `bin\x64`, not `bin\`. A
  missing `cublas64_13.dll` produces an exe that exits 53 with no message at all.

Toolchain used: CUDA 13.4 (nvcc V13.4.92) + MSVC 19.44 / VS 2022 Community + CMake 4.4.3,
driver 616.92. The CUDA Toolkit stopped bundling the Windows display driver in 13.1, so
installing it cannot disturb driver settings.

* **NVML (#30672)**: `nvml.h` comes from the CUDA 13.4 toolkit, `nvml.dll` is loaded at run time from System32 by the driver; nothing new to link or stage.
* **Version string**: `git archive` exports have no `.git`, so `--version` prints `commit unknown`; the export carries `FORK-COMMIT.txt`.

## Measured behaviour

Qwen3.8-27B, 262144 context, ~150k-token prompt, `--cache-ram 32768`, `-ctxcp 12 -cms 16384`, K/V `q8_0`, MTP draft (2026-11-29):

| | Q5_K_M | Q4_K_XL |
|---|---|---|
| first request | 172 s | 152 s |
| same prompt after a restart | 10.2 s | 9.3 s |
| tokens reused | 149,987 | 149,987 |

The entry is written at shutdown (CTRL_BREAK), about 5.8 GiB, and the stop took about 10 s. Not measured: ~250k entries, image prompts, eviction save, loss after a kill.

Serving profiles and speed tables: `win/PROFILES.md` in https://github.com/nazerim/ModelServe.

## Limits

* RAM gate: an entry bigger than `--cache-ram` never reaches disk (`server-slot-sched.cpp` alloc).
* A killed server loses RAM-only entries.
* Files hold prompt tokens in clear.
* The compat key excludes commit, `n_ctx` and batch sizes, so rebuilds usually keep the cache dir.
* Cache dirs written by the old #28092 patch (`.bin` files) are unreadable.
* `has_better` is RAM-only, see Known, not fixed under Local changes.
* LoRA: see Local changes, item 2.

## Related upstream items

* #17107 - KV persistence to disk; **closed, not planned** (2025-11-08 -> 2026-03-04).
* #20697 - feature request for `--cache-disk`; **closed, not planned** by the stale bot (2026-11-07).
* #26004 - "preserve context checkpoints across slot save/restore"; the **same class of bug** in the older `--slot-save-path` path. **Merged** 2026-10-08, before the base commit, so it is in this branch. The disk tier does not need it.
* #28092 - the previous patch, carried by the frozen `disk-cache-patch` branch; **closed, not merged** (2026-11-15).
* #32154 - slot scheduler + prompt running hash; **merged** 2026-11-15.
* #32303 - upstream disk cache (`--cache-disk`), carried by this branch; **open** as of 2026-11-28.
* #32434 - "server: slot_sched: fix lora and recurrent"; conflict with the PR, see Local changes.
* #28992 - "server : fix skipped prompt cache lookups"; conflict with the PR, see Local changes.
* #32828 - entry kept until restore succeeds; touches the same `load`, merges cleanly.
* #32080 - CTRL_BREAK clean shutdown.
