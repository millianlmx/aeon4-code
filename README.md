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

## Measure decode speed

```sh
cd ~/aeon4-code
./aeon4 bench
./aeon4 --prompt-tokens 200000 --tokens 768 bench
```

Add `--omlx` before `bench` if using oMLX. Each run streams six coding prompts and reports input tokens, cache hits, time to first token, decoded tokens and throughput. The long test uses Python standard library source, not your project. It checks three values hidden in the input, not whether the generated programs pass tests. The first cold prompt can take several minutes. Watch the `cached` column before comparing results. Each answer has an output limit, not a required length.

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
