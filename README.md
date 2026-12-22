# AEON4 Code

Run [Qwen4 35B A3B, AEON4 Code MLX](https://huggingface.co/Millian/AEON4-Code-35B-A3B-MLX-4bit) on a Mac with [Splash](https://github.com/incoai/splash) and [DFlash2](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2). Bring your own OpenCode, Oh My Pi or DeepSeek Harness. No cloud model account or API subscription needed.

## Start here

Use an M3 or newer Mac, macOS 26.4+, Homebrew, Git and Python 3.9+. Tested on a 48 GB M4 Pro. Budget about 35 GB for model files plus room for caches. Close other large models first. **Already using oMLX?** [Use that server instead](#use-omlx) to avoid a second copy.

```sh
brew install incoai/tap/splash
git clone https://github.com/millianlmx/aeon4-code.git ~/aeon4-code
~/aeon4-code/aeon4 check
```

The first run downloads the pinned model and draft from Hugging Face. Later runs reuse the cached weights. `check` verifies a tool call and the JSON Patch the model returns after reading a test fixture. It never runs generated code. Expect two `PASS` lines.

**Test your actual coding client:**

```sh
~/aeon4-code/aeon4 test
```

This runs every supported client on your PATH, one at a time on the same local server. Each must read a new temporary Python file and work out a result that isn't in the prompt. Test just one with `~/aeon4-code/aeon4 test omp`, `test opencode` or `test dsh`.

## Code in your own project

From the directory you want to work in, run one of these:

```sh
~/aeon4-code/aeon4 opencode
~/aeon4-code/aeon4 omp
~/aeon4-code/aeon4 dsh
```

OpenCode and OMP start in the terminal. DeepSeek Harness opens its local web UI. For a single prompt, pass arguments after the client name:

```sh
~/aeon4-code/aeon4 opencode run 'Explain the entry point. Do not edit files.'
~/aeon4-code/aeon4 --profile low omp -p 'Review the current changes. Do not edit files.'
~/aeon4-code/aeon4 dsh headless --permission-mode read-only 'Summarize this project.'
```

The launcher keeps your working directory, uses temporary client settings and stops its own loopback server on exit. It doesn't overwrite your default provider or retain session history. OpenCode uses `--standalone` without project configuration. OMP uses a temporary home. If you need your existing plugins and history, [connect your normal client](#keep-a-server-running) instead. These are real agents, not sandboxes. Check permissions and tool requests before using them on sensitive work.

### Install a missing client

Pick just the one you want. The launcher expects the executable on your PATH.

| Client | Install | Reference version |
| --- | --- | --- |
| [OpenCode 2](https://opencode.ai/docs/) | `npm install -g @opencode/cli@2.6.6` | 2.6.6, not OpenCode 1 |
| [Oh My Pi](https://github.com/can1357/oh-my-pi) | `brew install can1357/tap/omp` | 19.8.6 |
| [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness) | `npm install -g @deepseek-ai/dsh@0.3.0-rc.4` | 0.3.0-rc.4, Node `^24.22.3` or `>=26.13.1` |

## Choose a profile

Put launcher options **before** the command. For example, `~/aeon4-code/aeon4 --profile low test omp`.

| `--profile` | API model | Reasoning | Temperature |
| --- | --- | --- | ---: |
| `fast` (default) | `AEON4-Code:fast` | Off | 0 |
| `limited` | `AEON4-Code:limited` | Low effort, 96 thinking tokens | 0 |
| `low` | `AEON4-Code:low` | Low effort, no separate cap | 0 |
| `high` | `AEON4-Code` | High effort, no separate cap | 1 |

`low` can still spend the whole output allowance thinking. The client's output limit covers thinking and the visible answer. Standalone Splash sets the effort for the lifetime of the server. In oMLX the profiles are defaults, so explicit request options can override them.

If memory is tight, try `~/aeon4-code/aeon4 --context 32768 check`. The default context ceiling is 262,144 tokens. Smaller Macs may stream more weights from SSD. The reference speed is not a minimum.

## Use oMLX

Use this path **instead of** the standalone download. Install [oMLX](https://github.com/jundot/omlx/releases) and `brew install incoai/tap/splash`. Start oMLX, then run:

```sh
git clone https://github.com/millianlmx/aeon4-code.git ~/aeon4-code
cd ~/aeon4-code
./aeon4 setup-omlx
./aeon4 --omlx check
./aeon4 --omlx test
```

`setup-omlx` uses the local admin API to download missing weights through oMLX, select the Splash engine, set the context and sampling settings for this checkpoint, assign `AEON4-Code` and expose three profiles. It won't replace a conflicting alias or profile or change the global default model. Leave oMLX's own DFlash switch off: Splash handles DFlash2. For the reference settings, select INT8 KV and BF16 activations in **Settings → Integrations → Splash**. The installer leaves global settings alone.

The launcher reads the local port and key from `~/.omlx/settings.json`. `OMLX_PORT` and `OMLX_API_KEY` override them. Use an admin key for setup. For normal use, prefer an inference-only subkey in `OMLX_API_KEY`: the selected client receives the key in its process environment. Never share your settings file. Use `~/aeon4-code/aeon4 --omlx --profile low omp` from any project. The launcher doesn't stop your oMLX server.

For **Model Settings → Apply custom recipe**, run `./aeon4 --profile low recipe | pbcopy` on the Mac that has this repo. A recipe changes settings on the selected model, not its weights, engine or API alias. `setup-omlx` handles the complete installation.

## Keep a server running

```sh
~/aeon4-code/aeon4 --profile fast serve
```

Keep this terminal open. From another terminal use `~/aeon4-code/aeon4 --connect 8914 test` or point any OpenAI Chat Completions client at `http://127.0.0.1:8914/v1` with model `AEON4-Code:fast`. Set `SPLASH_API_KEY` in both terminals for authentication. Otherwise `serve` is unauthenticated on loopback. `--port` changes the serving port. Use the same `--profile` when connecting. Stop with Ctrl+C. Automatic per-command servers use random bearer keys and ports.

## Choose a DFlash2 draft

The default is still [incoai](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2). To try [Dari's agent-tuned draft](https://huggingface.co/dari-ai/Qwen4-35B-A3B-DFlash2-Agent) instead, use `./aeon4 --agent-draft serve`. The first run downloads that pinned draft. `--draft-dir PATH` selects a local BF16 draft. Both options work with a standalone server, not `--omlx` or `--connect`. Neither changes the target's verification rules.

### Train against local AEON4 weights

Run these steps **on AC power**, from the repository root. They require the oMLX Python environment used by `quantize/py`. Unload other models and stop any local inference server before capture. Point `TARGET` at the exact MLX weights you intend to serve. `DRAFT` must be an unmodified, unquantized Qwen4 DFlash2 directory. Only use trusted local model directories: the tokenizer can contain Python code.

```sh
TARGET="$HOME/.omlx/models/Shiftedx/AEON4-35B-A3B-LIBERATED-MLX-4bit-Tuned"
DRAFT="$HOME/.omlx/models/incoai/Qwen4-35B-A3B-DFlash2"

./quantize/py -m draft.corpus .draft/prompts.jsonl --count 200
./quantize/py -m draft.capture "$TARGET" "$DRAFT" .draft/prompts.jsonl .draft/capture
./quantize/py -m draft.train "$DRAFT" .draft/capture .draft/fit --steps 100 --every 50
```

The 200-prompt pilot uses synthetic examples: 35% tool use, 25% code generation, 20% editing, 10% debugging and 10% long prompts. Half cover multiple languages. The other half split evenly across PostgreSQL migrations, concurrent transactions, Go protocols, Go readers and larger Python projects. The generator never reads your projects or agent logs.

For sanitized examples, supply one JSON object per line with `kind`, `group`, OpenAI `messages` and optional `tools` and `domain`. Give variants of a task the same `group` to keep them on the same side of the validation split. Use several groups per domain. Treat captures as private: token IDs are reversible and the shared matrices come from the target.

Capture runs the local 4-bit target greedily with thinking off, up to 256 new tokens by default. It records teacher predictions and features for the draft, skipping overlong prompts and answers shorter than one block. Rerun the same capture command to continue. Training runs separately, without the 35B model, and simulates Splash's draft packing and [proposal vocabulary](https://github.com/incoai/splash/blob/1.9.1/docs/models.md#drafts). The learning objective follows the [Dari Qwen4 recipe](https://github.com/mupt-ai/dari-inference/tree/main/training/qwen4_dflash). MLX and Splash use different kernels; identical greedy outputs are not guaranteed.

For a 4-bit head, allow about 1.4 GB of shared weights, 4 KiB per captured token plus teacher scores, and about 11 GB for draft exports and the optimizer during a checkpoint write. Use a fresh capture directory for the packed head and FP32 teacher scores. Reduce `--anchors` if training runs short of memory. To resume, repeat the training command with `--resume` and unchanged settings. Use a fresh output directory to change the schedule.

When adapting a draft that already performs well, `--shuffle-epochs` visits every training turn before repeating any. One pass over 850 turns takes `--steps 425 --accumulate 2`. Optional `--anchor-pull 0.001` pulls each update 0.1% toward the starting weights at the peak learning rate and less as the rate decays. Neither option is enabled by default.

`validation.jsonl` replays the same held-out turns before training and at each save. It follows candidate branches and prompt copies until the first miss, then resumes at the target correction. It reports `tokens_per_cycle`, misses by depth and cause, and results by task and domain. `estimated_tokens_per_ms` uses fixed verification costs, not a GPU timer. It cannot predict live load or calibration changes. `last/` is the latest BF16 draft. `best/` only appears if a checkpoint beats the original on this estimate. Nothing replaces your serving draft automatically.

After charging, compare the two drafts on the same target, profile and workloads, one server at a time:

```sh
./aeon4 --model-dir "$TARGET" --draft-dir "$DRAFT" serve
# Stop the control server before trying the candidate, if one qualified.
./aeon4 --model-dir "$TARGET" --draft-dir .draft/fit/best serve
```

### Private M4 Pro build

With Python 3.12–3.14 and Xcode's Metal tools, build a patched Splash 1.9.1 alongside the unmodified control. Each destination must be new. No Homebrew or oMLX files change.

```sh
./kernels/build-m4 --stock .draft/control
./kernels/build-m4 .draft/m4
PATH="$PWD/.draft/m4:$PATH" ./aeon4 --model-dir "$TARGET" --draft-dir "$DRAFT" check
```

The patch targets small verification batches. It combines eligible stream mixing with the up projection, changes the two-row normalization choice on larger Apple9 GPUs, reuses affine coefficients and PLE inputs, and writes eligible GDN projections directly into the verification tape. `--defer-gdn` builds the separate recurrent-state experiment. `--router` adds the router experiment below. Neither is enabled by default.

For a separate build with only the verification kernels, use:

```sh
./kernels/build-m4 --verify-kernels .draft/verify-fast
PATH="$PWD/.draft/verify-fast:$PATH" ./aeon4 --model-dir "$TARGET" --draft-dir "$DRAFT" serve
```

This build groups memory accesses in single-lane 4-bit and 8-bit projections and schedules the shared expert earlier in eight-row batches. For AEON4’s eight routed experts, GPU lanes share the softmax calculations and the data needed to combine their outputs with the shared expert. Expert selection, precision, verification policy and draft stay the same. The build excludes the other M4 experiments. Warm up each build before comparing sustained speed; Metal can compile a new pipeline on its first use.

For a kernel comparison, use `--verify-rows all` on both standalone runs with the same draft, prompts and sampling settings. This fixes the verification width for a single request. Then measure normal use with the default `auto`: Splash picks a width from local timings, so even greedy answers can differ. Changing the draft can also change the output.

Compare `bench` with `PATH` pointing to each directory, keeping the target, draft and power state fixed. Omit the `PATH` override to use your installed engine.

### Optional M4 router experiment

This change is independent of the draft. It keeps three ranked expert scores per SIMD lane in [Splash's 256-expert router](https://github.com/incoai/splash/blob/1.9.1/runtime/metal/kernels/shared/moe.metal#L94-L139) and refills a lane only after it wins three times. It keeps FP32 scores, expert-ID tie breaks and the existing normalization. It is experimental: retaining more values in registers can also cost throughput.

Use a separate source checkout with Python 3.12–3.14 and Xcode's Metal tools. The first launch builds Splash. These commands do not patch the installed app.

```sh
git clone --depth 1 --branch 1.9.1 https://github.com/incoai/splash .draft/splash
cp kernels/aeon4_route.h .draft/splash/runtime/metal/kernels/common/
patch -d .draft/splash -p1 < kernels/splash-1.9.1-router.patch
PATH="$PWD/.draft/splash:$PATH" ./aeon4 --model-dir "$TARGET" --draft-dir "$DRAFT" serve
```

Compare with unmodified **1.9.1** using the same draft. Check greedy token IDs and decode speed separately before adopting either change. Omit the `PATH` override to return to the installed engine.

## Measure decode speed

```sh
cd ~/aeon4-code
./aeon4 bench
./aeon4 --verify-rows all bench
./aeon4 --prompt-tokens 200000 --tokens 768 bench
```

Add `--omlx` before `bench` if using oMLX. Each run streams six coding prompts and reports input tokens, cache hits, time to first token, decoded tokens and throughput. When Splash reports speculative cycles, `tok/cycle` is one plus accepted proposals divided by cycles, including prompt copies. A higher value may still be slower if verification takes longer. The long test uses Python standard library source, not your project. It checks three values hidden in the input, not whether the generated programs pass tests. The first cold prompt can take several minutes. Watch the `cached` column before comparing results. Each answer has an output limit, not a required length.

For tool-heavy sessions, compare `./aeon4 --tokens 128 bench-tools` with `./aeon4 --agent-draft --tokens 128 bench-tools` or `./aeon4 --draft-dir PATH --tokens 128 bench-tools`. These 24 short requests use greedy decoding, check the tool name and typed arguments, and never execute a tool. The server must report decode timing. This measures tool-call generation, not a whole agent turn or long-form code.

| Reference run | Weighted decode rate |
| --- | ---: |
| Six short coding prompts, 768 tokens each | 156.07 tok/s |
| 200,000 input tokens, 199,968 cached, 768 tokens each | 150.05 tok/s |
| Same cached input, 384 tokens each in another run | 135.72 tok/s |

[M4 Pro measurements](benchmarks/m4-pro.jsonl) used 20 GPU cores, 48 GB unified memory, oMLX 0.8.7, Splash 1.9.0, INT8 KV, BF16 activations and `fast`. Rates are total decoded tokens divided by total decode time. A separate cold 200k request took 237.6 seconds to its first token. The results are not end-to-end speed or a guarantee for other hardware, battery states, prompts or reasoning profiles.

## Model and calibration

The [published checkpoint](https://huggingface.co/Millian/AEON4-Code-35B-A3B-MLX-4bit) includes all model shards. It is a mixed-precision requantization of [Shiftedx's AEON4 MLX model](https://huggingface.co/Shiftedx/AEON4-35B-A3B-LIBERATED-MLX-4bit), derived from [AEON-7's LIBERATED weights](https://huggingface.co/AEON-7/AEON4-35B-A3B-LIBERATED-BF16) and Qwen4. It retains all eight active experts and the upstream refusal edit. Do not rely on refusals for safety. No training on user repositories was involved.

For an optional local rebuild, use the macOS oMLX 0.8.7 app, the original Shiftedx checkpoint at revision `b25a0bfaec480381660989621ac693e97f0c0383`, and an APFS destination on the same volume. Unload other models first. From this checkout:

```sh
cd quantize
./py calibrate.py "$BASE" moments.npz --tokens 4096
./py build_variant.py "$BASE" "$OUT" --clone --moments moments.npz --correlation 0.55 \
  '^model[.]layers[.](?![01][.])[0-9]+[.]linear_attn[.](in_proj_qkv|in_proj_z|out_proj)$=4' \
  '^lm_head$=4' 'self_attn[.][qo]_proj$=4'
```

Set `BASE` to the input directory and `OUT` to a new directory outside it. The calibration reads Python sources from the installed oMLX package. The offline Metal fitter updates 105 projections. See [the quantization record](quantize/quantization.json). App versions and numerical differences can affect the result. No rebuild or custom kernel installation is needed for inference.

[Apache 2.0](LICENSE). The model card includes attribution and the checkpoint's license. Third-party clients and the draft model have their own licenses.
