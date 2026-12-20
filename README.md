# roastbot-fpga – a roast chatbot on a $50 FPGA

A chatbot that roasts you, running entirely on a $50 FPGA board (Sipeed Tang Nano 20K). It started as a chatbot trained on one of my friend's texts, and I loved it so much I made a new one just for roasting you (yeah-my friend was good at that). The whole model lives on the FPGA, so the board works on its own.

- 12,067,072 parameters (16 layers, 4-bit weights)
- a reply takes about 8 seconds (the board writes six candidate replies and a small picker on the laptop chooses one)
- the model fills the board's whole 8 MB of memory
- the design fills about 99% of the FPGA's logic
- the board's replies match a Python model of the hardware bit for bit
- built with open-source tools (Yosys, nextpnr, Verilator, cocotb), no vendor IDE

MIT licensed (see `LICENSE`).

![The Tang Nano 20K board that runs the roast bot](docs/img/tang_nano_20k.jpg)

Be warned, the chatbot is pretty mean

```
you> fuck you
roast bot> you're crying because a tiny board laughed at your ass
you> ur just a bot
roast bot> so you lost to a tiny little piece of plastic and still can't get a joke? fuckin pathetic 😤
```

### Demo and Other Resources

- Try it on my website (open the Roast Bot project and click "Talk to it"): https://finnfreas.com/#projects
- How it works: [docs/how-it-works.md](docs/how-it-works.md)

### Installation

The trained model and a tested bitstream are in the repo, so you don't need to train or build anything :)

```bash
pip install numpy torch tokenizers
./chat.sh                                                # chat on your computer
openFPGALoader -b tangnano20k -f bitstream/roastbot.fs   # write the bitstream to the board
./chat.sh --board                                        # chat on the board
```

#### Detailed instructions

`./chat.sh` runs the exact same integer math as the board, so you get the same replies without one. Every chat starts from seed 1. Use `--seed random` for a new one, and `--seed <number>` to replay a chat.

### Building from Source

```bash
scripts/build_board.sh          # build the bitstream (if it doesn't place, try another seed: SEED=6)
python scripts/sdram_diag.py    # check the SDRAM timing on the board before you trust it
scripts/train_roastbot.sh       # train your own model (needs a GPU with 8 GB)
```

### Getting Started

Lines that start with `/` are commands:

| Command | |
|-|-|
| `/reset` | clear the conversation |
| `/temp 0.6` | sampling temperature (`auto` for the default) |
| `/cut 4` | lower is safer, higher is wilder |
| `/emoji 0.5` | how many emoji (0 is none) |
| `/best 6` | candidate replies per message; the best fit is shown |
| `/seed 7` | restart the random numbers (`random` for a new seed) |
| `/info` | layers, tokens used, settings and SDRAM size |
| `/quit` | leave |

### Talking to the Board

The board tools use the Tang Nano 20K's second USB serial port at 1,000,000 baud.

```bash
python src/link.py ping                        # link version and SDRAM status
python src/link.py load models/pr_board.pkl    # upload the model
python src/engine.py models/pr_board.pkl       # compare the Python engine with board.py (no board needed)
python scripts/board_check.py                  # compare board replies with the CPU
python scripts/convo_test.py                   # replay six scripted chats on the CPU
```

### Running the Tests

The tests need no weights, GPU or board, and run in under a minute:

```bash
pip install numpy torch tokenizers pyarrow pytest
python -m pytest -q tests
```

### Additional information

Here's the hardware in Vivado's schematic viewer. Vivado can't build for this Gowin chip, so I only had it draw the SystemVerilog on a stand-in Artix-7 part. The real build is Yosys and nextpnr.

The whole design: the USB link, the engine, the SDRAM controller and the clocks.

![Top-level schematic](docs/img/vivado_top.png)

Inside the engine: the sequencer, the lookup tables and the math units.

![Engine schematic](docs/img/vivado_engine.png)

Inside the matrix unit: 16 multipliers side by side and the adders after them.

![Matrix-vector unit schematic](docs/img/vivado_mv_unit.png)

ENJOY!!!
