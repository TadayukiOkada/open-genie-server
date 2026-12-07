# Platform Notes

*English | [日本語](./PLATFORM_NOTES.ja.md)*

Every measured number in this documentation — throughput, latency, how much
fits on a device, which model combinations co-exist — came from one machine.
This page says what that machine is, which of its properties are **not**
properties of the SoC, and how to find out what yours does instead.

> [!IMPORTANT]
> **We cannot tell you what your device is configured for, and neither can this
> documentation.** Guest memory and storage allocations differ between Qualcomm
> releases and are set when the image is built, so they are also yours to
> change. How many Hexagon NSP cores you may use is gated by your SKU's
> licence. Determine both on your own hardware, or ask Qualcomm. The figures
> below are a reference point, not a default and not a specification.

## The bench these numbers come from

| | |
|---|---|
| SoC | SA8255P |
| Execution environment | A Linux guest under a hypervisor, not bare metal. A second guest (Android) runs on the same SoC |
| RAM visible to the guest | **12.1 GiB** (`MemTotal: 12661020 kB`) |
| CPUs visible to the guest | 8 |
| Storage | 29.4 G filesystem holding the models, mounted at both `/home` and `/data`. The root filesystem is read-only — see [Installing on the device](#installing-on-the-device) |
| System Python | 3.10.14, without pip |
| Hexagon NSP cores in use | **2** — `/dsp/image/dsp/cdsp0` and `cdsp1`, addressed as `device_id` 0 and 1 |
| Subsystem restart (SSR) | **Not available.** `/sys/class/remoteproc` is empty inside the guest, so a wedged cDSP is recovered by power-cycling the board, not by restarting the subsystem |
| QAIRT | 2.49.40.260810, 2.49.1.260821, 2.50.0.260828, 2.51.0.260929 and 2.52.0.261104, `aarch64-oe-linux-gcc11.2` |
| Model bundles | Qwen3 w4a16 context binaries (0.6B, 1.7B, 4B, VL-4B), Gemma-4 E2B |

The Android guest on the same board is a second data point: **6.0 GiB** of RAM,
8 CPUs, QAIRT 2.48.40 `aarch64-android`. See
[Running on Android](./MANUAL.md#running-on-android).

**The memory and storage rows above are not defaults.** This guest was built
with more of both than the images it started from. There is no default we can
quote you: the allocation is a property of the image someone built for that
board, and different Qualcomm releases start from different numbers.

## What varies between platforms, and what it changes here

| What varies | Set by | What it changes in these docs |
|---|---|---|
| **How many NSP cores you may use — 1 or 2** | Your SKU's licence (Qualcomm gates SoC features per SKU) | Everything in [Multi Text Slots](./MANUAL.md#multi-text-slots). With one usable core, a `TEXT_SLOTS` entry at `device_id: 1` has nothing to bind to, the 1.31× concurrency figure does not apply (requests serialize on that core), and whether more than one bundle fits on that core depends on how they were exported and the order they load in (four slots of a single-context-length 1024 0.6B fit; two multi-context-length 0.6Bs do not; see [More slots than cores buys nothing](./MANUAL.md#more-slots-than-cores-buys-nothing) and [Loading two models at once](./MANUAL.md#loading-two-models-at-once)) |
| **RAM and storage given to the guest** | Whoever built the image; changeable at build time | Which bundles load at all, whether a second one fits beside the first, and how much of the `err 1002` behaviour you will meet |
| **Which filesystems are writable, and what the system Python ships with** | Whoever built the image | Where the server and its dependencies can be installed — [Installing on the device](#installing-on-the-device) |
| **The SMMU page-table pool behind DSP mappings** | Board integration; on this bench it belongs to the hypervisor and is 16 MB, and it is not visible from the guest | The actual `err 1002` ceiling, and therefore how many slots co-reside — see [Where the `err 1002` budget actually lives](#where-the-err-1002-budget-actually-lives) |
| **Guest vs. bare metal** | Board integration | Subsystem restart. Under a hypervisor the guest may not reach `/sys/class/remoteproc`, and then a wedged cDSP needs the board power-cycled |
| **QAIRT version and ABI** | You | Which SDK defects you inherit — see [QAIRT Version Issues](./QAIRT_VERSIONS.md) — and which library directory the server loads from ([Running on Android](./MANUAL.md#running-on-android)) |
| **The model bundle** | Whoever exported it | Context-length variants and AR length set the usable token budget; the quantization recipe decides whether you see defects like the mangled `<tool_call>` marker. Two bundles of the same model at different export settings do not behave alike |

Qualcomm's own documentation treats the second core the same way: selecting
which HTP device executes a model is described as an Auto-platform (SA-series)
facility, reached through an extension library, rather than as something every
target has.

## Finding out what your device does

**NSP cores.** Configure a slot at `device_id: 1` and start the server. It
either comes up and reports both slots ready, or it fails to create the device.
There is no reliable way to ask in advance — in particular, the presence of
`/dsp/image/dsp/cdsp1` tells you what the guest image exposes, not what your
licence permits, so treat it as a hint rather than an answer.

```bash
# Two slots, one per core. If the second cannot bind, startup says so.
# See MANUAL.md, "Multi Text Slots", for the ordering rule.
curl -sS http://<device>:8080/v1/server/status | python3 -m json.tool
```

**Memory and storage.**

```bash
grep -E 'MemTotal|MemAvailable' /proc/meminfo
df -h <the filesystem holding your models>
```

**Where you can install.**

```bash
mount | grep -E ' on / | on /home | on /data '   # "ro" on / means the system site-packages is read-only
python3 -m pip --version                         # "No module named pip" means use a venv
```

**Subsystem restart.** `ls /sys/class/remoteproc` — empty means you cannot
restart the cDSP from inside the guest, and recovery is a power cycle.

**Anything else — what the defaults are, what your SKU licenses, how the guests
were sized.** Those are Qualcomm's to answer, and the answer depends on your
board and your release. Ask them rather than inferring it from this page.

## Installing on the device

**On this bench, the server and its dependencies have to go into a virtualenv
under `/home/root`.** That is not a style preference. The guest's root
filesystem is mounted read-only and its system `python3` has no pip, so a venv
on the writable filesystem is the one place pip can run at all.

What the guest can write to:

| Path | Writable | |
|---|---|---|
| `/`, including `/usr` and the system `site-packages` | **No** | ext4 mounted `ro`, 1.5 G |
| `/home` and `/data` | **Yes** | **One** 29.4 G ext4 filesystem mounted at both, so `/home/root` and `/data/root` are the same directory. The models, the SDK and the venv all live here |
| `/tmp`, `/var`, `/run` | Until the next boot | tmpfs: held in RAM and emptied by a reboot — and a wedged cDSP is recovered by power-cycling the board. Not a place for a venv |
| `/persist` | Yes | The image's own settings (it backs `/etc/bluetooth`, `/etc/usb` and `/etc/build.prop`). Not for your files |

The system interpreter is Python 3.10.14 at `/usr/bin/python3`.
`python3 -m pip` fails with `No module named pip`, but `venv` and `ensurepip`
are there, and that is all a venv needs:

```bash
cd /home/root
python3 -m venv .venv                                    # ensurepip puts pip inside the venv
.venv/bin/pip install 'open-genie-server[logprobs,vlm]'  # or '.[logprobs,vlm]' from a checkout
.venv/bin/genie-server --config env_config.json
```

Running from a checkout without installing the package works the same way,
with the venv's interpreter: `.venv/bin/python3 genie-server.py`. Call the
venv's binaries by path rather than activating it — each `adb shell` invocation
starts a new shell, so an activation does not carry over to the next command.

**If the guest cannot reach PyPI.** This bench's guest reaches the network
through its host, but that is a property of the bench. Without a route,
download the wheels on any machine that has one — with `--platform`, pip picks
wheels for the platform you name rather than the machine it runs on — copy the
directory over, and install from it:

```bash
# On a machine with network access
pip download 'open-genie-server[logprobs,vlm]' -d wheels \
    --python-version 3.10 --only-binary=:all: \
    --platform manylinux2014_aarch64 --platform manylinux_2_28_aarch64
# On the device, after copying wheels/ to /home/root/wheels
.venv/bin/pip install --no-index --find-links=/home/root/wheels 'open-genie-server[logprobs,vlm]'
```

Match `--python-version` to the guest's `python3 --version`, and list the
manylinux tags its glibc accepts (`getconf GNU_LIBC_VERSION`; 2.35 here, so
both of the above). **With `manylinux2014_aarch64` alone the download still
succeeds, but quietly resolves to older releases** — when this was written,
pillow 12.2.0 instead of 12.3.0, and a `huggingface_hub` (a dependency of
`tokenizers`) old enough not to need `hf_xet`, which ships only
`manylinux_2_28` wheels.

## Where the `err 1002` budget actually lives

[Loading two models at once](./MANUAL.md#loading-two-models-at-once) describes
what `err 1002` does to you. This section says what it *is* on this bench, and
why almost none of it is a property of the SoC.

**The failure is not a DSP-side allocation.** Turning the SDK's own logging on
(`GENIE_LOG_LEVEL: "info"`, see [Configuration](./MANUAL.md#configuration-env_configjson)) puts
three lines in front of the one you normally see:

```
<E> fastrpc memory map for fd: 129 with length: 312475648 failed with error: 0x1
<E> Mapping buffer fd 129 to FastRpc failed on domain 3
<E> Failed to map weights buffer on host, err 3
<E> Failed to map shared weights for contextId 9 on deviceId 0, coreId 0, pdId 0, err: 1002
```

A context's shared-weights buffer — 298 MiB for the bundle in [the slot sweep](./MANUAL.md#how-many-slots-of-one-small-model-fit-and-what-each-costs) —
could not be mapped into a DSP protection domain **from the host side**.
`err 1002` is QNN's generic memory-allocation code, so it reads like the DSP ran
out of memory; the mapping is what failed. The guest kernel says the same thing
in its own words, and this is the layer where a hypervisor shows up:

```
virtio-mmio ...: invalid smmu da 0
virtio-mmio ...: can't get map da
adsprpc: genie-server: hfastrpc_mem_map: failed to map fd 129, len 0x12a00000, ... err -14
```

**On this bench the exhausted resource is a fixed SMMU page-table pool that
belongs to the hypervisor**, 16,384 KB, and it is neither DSP memory nor guest
memory — the system had 10.9 GB free at the moment of the failure.

**This consumption cannot be seen from the guest.** Nothing in the guest's
`/proc` accounts for it, which is why the manual spent so long unable to
predict `err 1002` from anything measurable inside the Linux side. It has to be
read from the hypervisor — QNX on this board — where the pool and its usage are
reported. Measured there:

| State | QNN contexts | Pool used |
|---|---|---|
| No model loaded, straight after a power cycle | 0 | **3,332 KB** |
| Four slots | 8 | **11,524 KB** |
| Six slots | 12 | **15,620 KB** |

**2,048 KB per slot of the bundle in [the slot sweep](./MANUAL.md#how-many-slots-of-one-small-model-fit-and-what-each-costs)**,
which makes the cap arithmetic rather than folklore: `(16,384 − 3,332) / 2,048
= 6` slots, and **a seventh needs 2,048 KB against the 764 KB left**. Both
numbers match what that sweep measured from the outside.

> [!NOTE]
> *(Corrected.)* An earlier revision said this pool is charged **1,024 KB per
> QNN context**, so that the cap is per context rather than per byte. That held
> for this one bundle only. The charge follows **the address space a slot
> maps**: a 4 KB-granule page table takes 4 KB for every 2 MiB of DSP address
> space mapped, and the pool hands it out in 256 KB units. The
> multi-context-length export of the same 0.6B creates the same two QNN
> contexts and costs **4,864–5,120 KB**, because its six graphs map more —
> their I/O tensors, spill-fill and op data, and, while a context loads, one
> I/O buffer as large as all of them together (732 MiB for its second
> context). Counting 2 MiB regions in the address-space map below gives the
> pool's usage to its 256 KB unit wherever the map could be read.

**There are two limits, not one.** The pool above caps how much can be mapped
in total. Separately, **each FastRPC client (assigned an SMMU context bank per
`(process, core, pd)` session) has its own 4 GiB IOVA address space**, and
every mapping has to find a contiguous run in it (so two cores in the same
process, or two processes both reporting `pd 0`, use separate 4 GiB windows,
even though QNN's placement budget is shared per `pdId` across cores within
one process and all of them share the single hypervisor page-table pool):

- A mapping starts on a multiple of the largest power of two not above its
  size — a 298 MiB weights buffer on a 256 MiB boundary, a 732 MiB buffer on a
  512 MiB one — at the lowest address where it fits.
- That fragments. Two multi-context-length 0.6B slots on one core fail with
  1,347 MiB of that pd's IOVA window free, because no hole runs 732 MiB
  from a 512 MiB boundary: the first slot's load-time buffer was freed, and
  that slot's own 262 MiB I/O buffer took its place.
- The pool had room at that moment. The hypervisor reports running out of
  address space and running out of pool differently; the guest sees the same
  `err 1002` for both.

**Which protection domain a context lands on is decided by a budget, not by a
count.** Contexts go to pd 0, pd 2, pd 4 … — each to the first domain whose
budget still has room. The budget is **one per domain number, shared by both
cores**, and a context is charged its shared weights plus its graphs' I/O
tensors, spill-fill buffers and op data, as the context binary's metadata
lists them. Across 24 start-ups every placement fits a budget between
3,403,453,184 and 3,503,631,616 bytes, about 3.4–3.5 GB. For the CL1024 bundle
alone this comes out as contexts 1–7 to pd 0, the 8th to pd 2, the 9th back to
pd 0 and the 10th onwards to pd 2, which an earlier revision described as the
rule itself. *(Corrected: that sequence breaks as soon as bundles are mixed —
with two multi-context-length slots and one CL1024 slot, the 5th context goes
to pd 2.)*

**That is the mechanism behind the load-order rule** in the manual. With five
CL1024 slots on one core listed first, contexts 1–7 fill that core's pd 0, and
the 9th comes back to pd 0 by budget — but its 298 MiB weights find no free
256 MiB boundary left in that pd's IOVA window, while the pool still has
4.6 MB free. List the other core's slot first and its two contexts take part of
pd 0's budget, so the first core's pd 0 holds five contexts instead of seven
before the 9th arrives — and the 9th fits (six contexts on that core's pd 0 in
total: contexts 3, 4, 5, 6, 7, 9). Four slots on one core plus two on the other
passes because the
9th context goes to the other core. And since the budget is shared across
cores, **a slot on one core moves contexts on the other**: two
multi-context-length 0.6B slots that cannot share a core on their own do load
there once a CL1024 slot on the other core has loaded first, because it pushes
the second slot's larger context to pd 2. The same three slots on one core —
two CL1024 and one multi-context-length — load in one order and fail in
another. All four of those outcomes were predicted from these rules before they
were measured.

> [!WARNING]
> **The reported pool `Used` figure is a high-water mark within one boot; failed
> startups, by contrast, genuinely lose pool pages.** On a **clean** stop, freed page tables
> are returned to the hypervisor SMMU service's internal page cache and are
> **reused** by subsequent reloads — so `Used` neither drops when stopping the
> server nor rises when cleanly reloading the same configuration. By contrast, a
> startup that **fails** with `err 1002` leaves teardown incomplete and does not
> return its page tables for reuse, so repeated failed attempts walk the pool
> down until nothing can be created at all and startup fails with `Failed to
> create device: 14001`. At that point the server process may not exit even
> under `SIGKILL`, a guest reboot cannot complete because it still holds a
> filesystem, and recovery is a board power cycle. Only a power cycle returns
> the high-water mark to baseline. This is the reason the manual tells you to
> judge co-residency on the first startup after a power cycle — and the reason a
> **failed** startup is worse than it looks.

**None of this transfers to a differently integrated board.** The page-table
pool is the hypervisor's, its size was set when that image was built, and on a
platform without one the accounting will be somewhere else entirely. What
should transfer is the shape of the problem: the budgets `err 1002` runs into
are *mapping* budgets — page tables and the DSP's address space — they follow
how much is mapped rather than how many contexts there are, and they are not
visible from the guest. Where to look on your own platform is Qualcomm's to answer.

## Node creation order inside a VLM slot

A VLM slot creates its **text-generator node first**, then the image encoder and
the text encoder, whatever order the bundle's own genie-app script uses (the
pipeline is still wired as the script says). There is no setting for it,
because the other order has failed on two SDK versions for two different
reasons, and nothing has been found that the script's order does better.

**QAIRT 2.49.** With the image encoder created first, creating the
text-generator fails with `Could not create context from binary for context
index = 2 : err 1002`. This reproduces with the stock `genie-app` running the
SDK's own `genie-app-script.txt`, so it is not something this server
introduces. 2.50.0 runs that script in its own order.

**QAIRT 2.51.0: the order still decides whether a large bundle loads on one
core.** Measured on a QCS9075 evaluation kit (Ubuntu, no hypervisor),
QAIRT 2.51.0 `aarch64-oe-linux-gcc11.2`, with `genie-app`, an `info` log and a
Qwen3.5-4B bundle with an image encoder and an 8192-token context, all on
`device_id` 0. The bundle has three context binaries: the image encoder and the
language model in two parts.

- **Image encoder first: the load fails.** The three contexts are charged about
  392, 2,569 and 415 MB, about 3.38 GB together. That is under the budget of
  one protection domain (see [the section above](#where-the-err-1002-budget-actually-lives)),
  so all three go to pd 0, and creating them succeeds. Then the text-generator
  registers its 242 MB I/O buffer (the KV cache and the linear-attention state)
  in pd 0, and that fails:

  ```
  <E> fastrpc memory map for fd: 63 with length: 242123016 failed with error: 0x1
  <E> Mod 4 failed for fd: 63, size: 242123016, pd: 0, with error 8003
  <E> Failed to register memHandles for conext 2 on pdId 0, coreId 0, device 0. Current PD has ~2859.37 MB in use
  ```

  A failed **I/O registration is not retried in another domain**, so the
  text-generator node is not created (`memRegister ERROR(8003)`, then
  `Failed to create the Genie Node`).
- **Text-generator first: the load succeeds.** The language model's two
  contexts go to pd 0 and register their I/O there. The image encoder's 337 MB
  weights then fail to map in pd 0, and the context is created again in pd 2,
  successfully: a failed **weights mapping is retried in the next domain**. An
  image request on this order ran to the end with no error at the console.

So the second order leaves error lines in an `info` or `error` log on a load
that succeeded:

```
<E> Failed to map weights buffer on host, err 3
<E> Context create from binary failed for deviceId 0 coreId 0 pdId 0 for context 3, err 1002
```

Do not read them as a failed load. Whether it recovered is what follows them:
`Context 3 failed on pd 0`, a line naming `pdId=2`, then
`QnnContext_createFromBinary done successfully`.

**A smaller bundle can be the one that fails.** Another build of the same model
keeps its LM head as constants in each of the second part's two graphs instead
of as weights the graphs share, so that part is charged 730 MB instead of
415 MB. It no longer fits in pd 0 beside the other two, goes to pd 2, and
leaves pd 0 room for the I/O. That build loaded with the image encoder first.
Placement follows the budget, so the build that needs less is the one that
shares a domain with the image encoder.

For these bundles the charge has to include the graphs' constant data as
well: the image encoder's weights are constants, not shared weights. Counted
that way, the budget predicted where every context went in all four
combinations measured, mixing the two builds' parts. Counted without it,
every context would have gone to pd 0. The budget also lets the SDK place a
context in a domain where its I/O later cannot be registered: what actually
mapped in pd 0 was less than the budget allowed.

What this means for a deployment:

- **The server already uses the order that loaded**, and nothing needs
  setting. Checked through the server with this bundle as the only slot (a VLM
  slot with no `device_id`, which the SDK put on device 0, and
  `GENIE_LOG_LEVEL: "info"`): the slot was ready in 4 s, the image encoder's
  weights moved from pd 0 to pd 2 as above, and a greedy image request was
  answered correctly (30 tokens, `stop`).
- **Text slots in the same process charge the same budget.** A text slot
  created before the VLM slot (`SLOT_LOAD_ORDER: "text-first"`) can change
  where the VLM slot's contexts go. That combination has not been measured with this
  bundle.
- **This has not been checked on the SA8255P bench.** The budget and the
  fallback are the SDK's, but what fits in a domain is a property of the
  platform's mapping, as the section above describes.

## VLM bundle layouts

`genie_server/vlm_layout.py` reads a VLM bundle's node configs, connections,
and static tensors from the bundle itself (its genie-app script, or
`metadata.json`, when it ships one) instead of this server hard-coding them
per model — see [Bundle layout auto-read](./MANUAL.md#bundle-layout-auto-read).
The bundles this was verified against differ more than the topology alone
suggests:

| Bundle | Node configs | Script | Static tensors | Resolution comes from |
|---|---|---|---|---|
| AI Hub Qwen3-VL-4B (genie / geniex_qcs9075) | `img-enc-htp.json` `text-encoder.json` `text-generator.json` | `genie-app-script.txt` | cos/sin/2 masks (`sample_inputs/`) | `metadata.json` `genie.vision_preprocessing` (512²) |
| Qwen3-VL-4B DeepStack tutorial (0.2.0.0) | `image_encoder.json` `text_encoder.json` `text_decoder_vlm_base.json` | `VLMScript_base` | none (position ids/masks computed on device) | image-encoder `vision-param` (in patches) |
| Qwen3-VL-2B tutorial | `image_encoder.json` `text_encoder.json` (FP32 LUT, no bos) `text_decoder.json` | `LMMScript` | none | image-encoder `vision-param` |
| Gemma 4 E2B (qairt_convert / Qualcomm) | `image-encoder.json` `text-encoder.json` `text-generator.json` | `genie_app_image.txt` | none | image-encoder `vision-param` + pooling |

Every one of these loads with no `VLM_SLOTS[]` override beyond `model_root` —
`spec` (the family) auto-detects, and the layout comes from whichever priority
in [Bundle layout auto-read](./MANUAL.md#bundle-layout-auto-read) the bundle
matches first.

### GenieX VLM bundles are out of scope

A GenieX-format multimodal export (as of this writing, only seen for Gemma 4
E4B) ships a single `dialog` config and **no** `image-encoder`/`text-encoder`/
`text-generator` node configs — the whole pipeline is folded into one dialog,
the same shape a text-only bundle uses. `vlm_layout.py` has nothing to read in
that shape: there is no script, no `metadata.json` `genie.pipeline`, and none
of the fixed node-config filenames it falls back to. Rather than fail with a
confusing "file not found", a bundle that looks like this is refused at
startup with the reason stated plainly. Supporting it would mean a third,
`GenieDialog`-based code path for VLM slots — a materially different shape
from the `GenieNode`/`GeniePipeline` composable pipeline this whole subsystem
is built on — which is out of scope for now.

## Prefix cache on a sliding-window bundle (Gemma 4)

The prefix KV cache ([Prefix KV Cache](./MANUAL.md#prefix-kv-cache)) saves and restores the KV
state with `GenieDialog_save` / `GenieDialog_restore`. On the stock libGenie of QAIRT 2.49.40
through 2.51.0 that pair does not work for a bundle with a **sliding-window cache group**, which Gemma 4 has
(the `swa_` group: window 512, graph context 768). The group holds at most
`graph context - AR length` entries — **640** with the AR-128 prefill graph on the Gemma 4 E2B
bundle measured here — and the SDK saves and restores it as if it were the full-length group.

Measured on an SA8255P with `gemma4_e2b_it_qat` (context 4096, AR-128 + AR-1), greedy, comparing
a restored dialog with the same two-step run that did not save and restore:

| System-prompt prefix | Stock libGenie |
|---|---|
| up to about 630 tokens | identical |
| about 650 tokens and more | the restored dialog's output differs (a run at 709 tokens restarted the prompt's table instead of answering) |
| about 1500 tokens | the server process dies with SIGSEGV on the first request that hits the cache |

The boundary lies between 631 and 649 tokens, i.e. the group's budget. The defect is in the SDK
(the same code is in QAIRT 2.50.0), and it applies to any client of `GenieDialog_save` /
`GenieDialog_restore`, not to this server in particular.

**On a stock 2.51.0 it is still there, with one difference through this server.** A standalone
reproducer gives the same result as on 2.49.40: different output at 700 tokens, SIGSEGV at 1540.
Through this server, with a 1540-token system prompt, all six requests that hit the cache came
back as broken output (the same few tokens repeated) and the process stayed up. Do not read that
as safer: the output is wrong either way, and the reproducer shows the crash is still reachable.

**QAIRT 2.52.0 fixes it.** With the same reproducer and bundle on a stock 2.52.0.261104, 700- and
1540-token prefixes restore to the same logits as the unrestored run. What follows is for 2.51.0
and older.

**What to do.** With the stock SDK keep a Gemma 4 system prompt that you warm up under about 600
tokens, or do not call `POST /v1/prefix/warmup` for that model: a normal request that misses the
cache does not populate it and runs the full prompt, so nothing else needs switching off. The
server does not check the length for you; by the [design rule](../README.md) it does not hide SDK
defects unless you ask it to.

A second, smaller SDK defect sits in the same area: when a prompt longer than the window budget
is sent as two queries (which is what a cache hit does, and also what a client that splits a
prompt does), the value cache is not moved correctly when the window evicts. It shifts the logits
slightly (worst-step KL 0.015 to 0.09 in the same runs) but did not change the greedy output in
our tests. **QAIRT 2.52.0 still has this one** (worst-step KL 0.091, against 0.003 with the fix).
The extra BOS on a hit ([Prefix KV Cache](./MANUAL.md#prefix-kv-cache)) is a third; 2.52.0 fixes
it.

We have written all three up for Qualcomm with patches. A libGenie built with the patches
restores bit-identically to the unrestored run at 312, 709, 1006 and 1548 prefix tokens and
makes a hit about 18% faster end to end than a full prefill (1423 to 1168 ms per request, a
1540-token system prompt, on the bench). Patches are not shipped here: they need a rebuild of the
SDK's example sources. What the fixed library changes for you is only that the limits above go
away.

## Qwen3.5 (linear-attention) bundles

Qwen3.5 mixes full-attention layers with linear-attention (Gated DeltaNet) layers. A Genie
bundle of it marks this with `"linear-attention": true` under `dialog.engine.model` in
`genie_config.json`, and keeps a recurrent and a convolution state per linear-attention layer
next to the KV cache. `GenieDialog_save` / `GenieDialog_restore` save and restore the KV cache
only, and that state cannot be rewound either, so the server turns the prefix cache off for such
a slot (see [Prefix KV Cache](./MANUAL.md#prefix-kv-cache)). Every request is prefilled whole;
`GenieDialog_reset` between requests does clear the state.

On QAIRT 2.53.0, `PREFIX_CACHE_BACKEND: "sdk"` gives such a slot the SDK's own prefix cache,
which saves that state with the KV cache. On Qwen3.5-2B (8192-token context) an 880-token
system turn was saved as 768 tokens and hit with the uncached answers; time to first token went
from 1.9 s to 0.58 s on a QCS9075 evaluation kit and from 3.5 s to 1.0 s on an SA8255P at a lower
clock. A stock 2.53.0 library also answers a `temperature: 0` request on this bundle differently
after a reset
([D8](./QAIRT_VERSIONS.md#d8--2530-writes-past-a-kv-buffer-on-some-split-bundles));
a library with the fix gives the same answer every time. See [MANUAL § The SDK's prefix cache](./MANUAL.md#the-sdks-prefix-cache-qairt-252).

Checked on an SA8255P with QAIRT 2.51.0, one slot on `device_id` 0, a Qwen3.5-2B bundle with an
8192-token context (4-bit LPBQ weights with some layers at 8 bits, 16-bit activations):

| Check | Result |
|---|---|
| Same greedy request twice | identical replies |
| A 7,021-token prompt, then a short request | 26.6 s for the long one (200 tokens generated); the short reply is identical to the one before it |
| A prompt over 8,192 tokens | `400 context_length_exceeded`, before the SDK is called |
| Tool call, then the tool result back | `get_weather(city="Tokyo", days=3)` with `days` an integer; streamed the same; the follow-up answer used the result |
| `enable_thinking: true` | the reply starts with `<think>\n`, streamed or not |
| `POST /v1/prefix/warmup` | `422`, naming the linear-attention state |

Use QAIRT 2.51.0 or later for these bundles if requests come near the context size: on the stock
2.49.40 library a request that went past the context size minus the AR length broke the dialog for
every request after it (the reset defects in [QAIRT Version Issues](./QAIRT_VERSIONS.md)).

The server does not convert models; a Qwen3.5 bundle is something you build. The `qwen3_5`
template is picked from the bundle directory's name, so keep `qwen3_5` (or `qwen3.5`, `qwen35`)
in it, or set `CHAT_TEMPLATE`.

### Image input

A Qwen3.5 bundle with an image encoder goes in `VLM_SLOTS` and is detected as the `qwen3_5_vl`
family (see [MANUAL § VLM](./MANUAL.md#vlm-multimodal-support)). Checked on an SA8255P with
QAIRT 2.51.0, one slot on `device_id` 0, a Qwen3.5-4B bundle with a 4096-token context
(4-bit weights, 16-bit activations, a 512 x 512 ViT):

| Check | Result |
|---|---|
| Greedy, one image, served as `qwen3_vl` (before this family) | `<think>\n</think>\n\n` and nothing else, 4 out of 4 |
| Greedy, the same requests as `qwen3_5_vl` | a description of the image, 115 tokens, ending on its own (`stop`); identical across repeats |
| A different image | a description of that image |
| A Japanese instruction | a Japanese description |
| `enable_thinking: true` | the reply starts with `<think>\n`, closes it and answers |

The same bundle run with `genie-app` and a prompt ending at the bare `<|im_start|>assistant\n`
stopped after two tokens under greedy decoding, and kept generating when the prompt ended
with `<think>\n` (reasoning) or the empty think block (an answer), so it is the prompt and not
the server that made the difference. Video input goes through the same path as Qwen3-VL's and has not been checked on a
device.

Thinking is off by default, as on a `qwen3_5` text slot. That is the default of Qwen3.5-2B's
own `chat_template.jinja`; Qwen3.5-4B's turns thinking **on** unless told otherwise, so send
`enable_thinking: true` to a 4B slot to get what its template gives.

## Reading the rest of this documentation

These claims are measurements from the bench above. They are honest about that
machine and say nothing about a differently configured one:

- **~1.31× throughput from a second slot**, and the prefill/decode split that
  explains where the rest went — [Multi Text Slots](./MANUAL.md#multi-text-slots)
- **Which model pairs are co-resident**, and that the answer depends on which
  model loads first rather than on the total size —
  [Loading two models at once](./MANUAL.md#loading-two-models-at-once)
- **`err 1002` thresholds**, including that a second core's allocation counts
  against the first — and [where that budget actually
  lives](#where-the-err-1002-budget-actually-lives), which is a property of this
  board's integration and not of the SoC
- **`QnnHtp.poll` costing ~260% CPU for no latency gain** —
  [QnnHtp.poll](./MANUAL.md#qnnhtppoll-costs-260-cpu-and-buys-nothing-here)
- **The 36 measured hot-swaps** whose outcome did not follow from the models
  involved — [Switching Models and LoRA](./MANUAL.md#switching-models-and-lora)
- **Per-model behaviour** — the mangled `<tool_call>` marker, the token budgets,
  the template families. These are properties of specific bundles, not of the
  SoC or of the models' names

Where a number matters to your deployment, measure it on your device.
[tests/integration/](../tests/integration/) runs the hardware suite from a host
that can reach the board, and `measure_ttft_tps.py` / `measure_parallelism.py`
beside it are the scripts that produced the throughput tables above.
