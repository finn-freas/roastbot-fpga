roastbot-fpga – a roast chatbot on a $50 FPGA
=============================================

A chatbot that roasts you, running entirely on a $50 FPGA board (Sipeed Tang Nano 20K). It was originally built as a chatbot trained on one of my friend's texts, and I loved it so much I decided to make a new one dedicated to roasting you (yeah-my friend was good at that). The hardware is written to hold the whole model on the FPGA, so the board works on its own.

It's a 16-layer, 12-million-parameter language model:

- 12,067,072 parameters (16 layers, 4-bit weights)
- a reply takes about 8 seconds (the board writes six replies on its own, word after word, and the laptop picks the one that fits what you said)
- the model fills the board's whole 8 MB of memory
- the board's replies match a Python model of the hardware bit for bit
- built with the open-source tools (Yosys, nextpnr, Verilator, cocotb), no vendor IDE

roastbot-fpga is free software licensed under the MIT license (see `LICENSE`).

![The Tang Nano 20K board that runs the roast bot](docs/img/tang_nano_20k.jpg)

Be warned, the chatbot is pretty mean

```
you> fuck you
roast bot> you're crying because a tiny board laughed at your ass
you> ur just a bot
roast bot> so you lost to a tiny little piece of plastic and still can't get a joke? fuckin pathetic 😤
```


Demo and Other Resources
========================

Try it yourself on my website (open the Roast Bot project and click "Talk to it"):
- https://finnfreas.com/#projects

How the hardware and the model work:
- [docs/how-it-works.md](docs/how-it-works.md)


Installation
============

### TL;DR

The trained model and a tested bitstream are in the repo, so you don't need to train or build anything :)

```bash
pip install numpy torch tokenizers
./chat.sh                                                    # chat with it on your computer
openFPGALoader -b tangnano20k -f bitstream/roastbot.fs       # or write the bitstream to the board's flash
./chat.sh --board                                            # and chat with it on the board
```

### Detailed instructions

`./chat.sh` runs the exact same integer math as the board, so you get the same replies without one. Every chat starts from seed 1, so the same messages always get the same replies. `./chat.sh --seed random` picks a new seed and prints it, so you can replay a chat later with `--seed <number>`.

The repo holds the model as `models/pr_board.pkl.xz`. The first chat unpacks it to `models/pr_board.pkl`, and `xz -dk models/pr_board.pkl.xz` does the same without starting a chat. `chat.py --board` uploads the model itself when the board does not hold it. `FB_MODELS` points the chat tools at another models directory.


Building from Source
====================

To build the bitstream yourself:

```bash
scripts/build_board.sh
```

Not every placement seed places, so try a few (`SEED=6 scripts/build_board.sh`), and check the SDRAM timing on the board with `scripts/sdram_diag.py` before you trust it.

To train your own model from scratch, run `scripts/train_roastbot.sh` (needs a GPU with 8 GB).


Getting Started
===============

Lines that start with `/` are commands, not messages:

| Command | |
|-|-|
| `/reset` | clear the conversation |
| `/temp 0.6`, `/temp auto` | sampling temperature, which must be above 0 (`auto` goes back to the default) |
| `/cut 4`, `/cut 0` | only words within this distance of the best one can be picked, so lower is safer and higher is wilder; 0 or more |
| `/emoji 0.5` | how many emoji, where 0.5 is about every other reply, 1 is more and 0 is none; 0 or more |
| `/best 6`, `/best auto` | how many candidate replies to write per message (1 turns it off); the one that fits your message best is shown (`FB_PICK=off ./chat.sh` goes back to the old way of picking) |
| `/seed 7`, `/seed random` | restart the random numbers from a seed |
| `/info` | the layer count, tokens used, current settings and SDRAM size |
| `/quit` | leave (so do `/q` and `/exit`) |

A bad value prints a message and leaves the setting as it was.


Talking to the Board
====================

`link.py`, `chat.py --board` and the board scripts open the Tang Nano 20K's second USB serial port at 1,000,000 baud. The port is the `/dev/serial/by-id/*SIPEED*if01*` device when one exists and `/dev/ttyUSB1` otherwise. If the port cannot be opened, the tools print the reason and exit.

```bash
python src/link.py ping                          # print the link version and SDRAM status
python src/pack.py models/pr_board.pkl           # write models/pr_board.sdram.bin
python src/link.py load models/pr_board.pkl      # upload that image and verify its checksum
python src/engine.py models/pr_board.pkl [tokens]   # run the Python model of the engine and compare its logits with board.py
python scripts/board_check.py [model] [--best] [--argue]   # compare board replies with the CPU
python scripts/sdram_diag.py [rounds [words]]    # SDRAM read/write test (default 20 rounds, 65536 words)
```

`engine.py` packs the model, runs random tokens (48 by default, at most the model's context length) through the bit-exact model of the FPGA engine and through `board.py`, prints on how many tokens the logits match, and estimates the time per token on the board. It needs no board. `board_check.py` takes the model name, which is `pr` for `models/pr_board.pkl` and the default. `--best` compares the multi-candidate reply path and `--argue` uses a set of confrontational prompts instead of the neutral ones. `sdram_diag.py` takes a number of rounds (0 or more) and a word count from 4096 up to 131072.

```bash
python scripts/convo_test.py [model] [norepeat] [repeat=X] [emoji=X]   # replay six scripted chats on the CPU
```

`convo_test.py` prints the replies for a fixed set of short conversations, with the estimated time each would take on the board. `norepeat` turns the repetition penalty off, and `repeat=` and `emoji=` set the penalty for repeated text and repeated emoji.


Data Scripts
============

Some data scripts need no model. `strip_openers.py`, `copy_check.py` and `mom_cap.py` read and write folders under `data/people/` that hold `train.jsonl` and `val.jsonl`; `unigram.py` and `emoji_slots.py` use the tokenizer files in `data/tok/`:

```bash
python scripts/strip_openers.py --src NAME --dst NEW [--max-q 4] [--min-rest 3]   # cut a short leading question from bot lines, into a new folder
python scripts/copy_check.py NAME[,NAME...] [drop]   # count bot lines that copy a data/style example; `drop` cuts the chats after the first one
python scripts/mom_cap.py [CAP]                      # keep at most CAP chats per example line in rb_mom (default 25)
python scripts/unigram.py [output_dir]               # write generic_unigram.npy from the tokenized validation set
python scripts/emoji_slots.py                        # write the emoji slot list to the tokenizer folder
```

`strip_openers.py` refuses to write into a `NEW` folder that already exists. `mom_cap.py` and `copy_check.py ... drop` rewrite the files in place. Each of these scripts prints its usage with `-h`.


Running the Tests
=================

The Python unit tests need no weights, datasets, GPU or board. They run on the CPU in under a minute:

```bash
pip install numpy torch tokenizers pyarrow pytest
python -m pytest -q tests
```


Additional information
======================

Here's what the hardware looks like in Vivado's schematic viewer. Vivado can't build for the Gowin chip on this board, so I only had it read the SystemVerilog and draw it (on a stand-in Artix-7 part). The boxes are plain registers, muxes, adders and multipliers, not what actually ends up on the chip, and the Gowin PLL is just an empty box. The real build is Yosys and nextpnr.

The whole design: the USB link, the engine, the SDRAM controller and the clocks.

![Top-level schematic](docs/img/vivado_top.png)

Inside the engine: the sequencer that steps through the model, the lookup tables, and the units that do the math.

![Engine schematic](docs/img/vivado_engine.png)

Inside the matrix unit, where most of the multiplying happens: 16 multipliers side by side and the adders after them.

![Matrix-vector unit schematic](docs/img/vivado_mv_unit.png)

ENJOY!!!
