# How it works

[← back to the README](../README.md)

The board is a Sipeed Tang Nano 20K. It has a small Gowin FPGA (about 20K LUTs, 48 multipliers and 46 block RAMs) and 8 MB of SDRAM. That's really tiny for a language model, so pretty much this whole project came down to two problems: fitting the model in 8 MB, and getting it out of the SDRAM fast enough.

## The model

It's a small Llama-style transformer that I kept shrinking until it fit. It has 16 layers, a width of 256, 8 query heads sharing 2 key/value heads, a 704-wide SwiGLU feed-forward, a 3,072-token vocabulary (with room for emoji) and 512 tokens of context. The weights are 4-bit.

There's no floating point on the FPGA, so it's all integer math. The hard parts like softmax, normalizing and the sigmoid use small lookup tables. `src/board.py` does the exact same math in Python, and the board has to match it bit for bit.

## Training it

First I trained a base model from scratch on a ton of everyday conversation (the SODA dataset plus Reddit reply chains), just so it learns English and how a chat goes back and forth.

A model this small can't learn to roast from a few examples, so I had a bigger 4B model running on my computer write around 10,000 short chats where someone talks to the bot and it roasts them back. I showed it funny TikTok comments and a bunch of comebacks so it got the tone right. No slurs, nothing about groups of people and no suicide jokes.

Then I had the big model go back over every chat and score whether the bot's lines made sense. I dropped the worst ones, plus copies of the examples and "your mom" lines that didn't come right after an insult, which left about 8,100 chats.

I fine-tuned the small model on those, with a little normal chat mixed in so it doesn't forget how to talk. It learns from the big model's top guesses for each word, not just the word that got written, and that helps a lot at this size. Last, I squish it down to 4-bit and pack it into one 8 MB image for the board.

`scripts/train_roastbot.sh` runs the whole thing (you'll need a GPU with 8 GB). The base model, the roast chats and the finished model are all in the repo, so you can start from any step, like fine-tuning it on your own chats :)

## Picking a reply

When you send a message, the board runs it through all 16 layers, then writes up to 6 different replies on its own, picking each word at random from the likely ones. Anything that loops, repeats itself or breaks the rules gets thrown out.

Small models LOVE safe replies that fit after anything ("fuck off, you're a loser"). So the laptop scores the 3 best replies again as if you'd said nothing, which shows how much each one actually depends on what you said. Then a small learned picker (`src/picker_v2.py`) weighs that against how natural each reply sounds and picks the one you see. The winner goes back into the chat memory so the bot remembers what it said.

"Your mom" lines only show up right after you insult it, and never too close together (yeah, I had to make rules for that).

## The hardware

The model is way too big for the FPGA's own memory, so the whole 8 MB gets streamed out of the SDRAM for every single token. Almost every design choice I made is about using that stream well.

I packed the model like a little program. It has the weights, the word table, the lookup tables, room for the chat memory, and a list of steps (multiply this, normalize that, run attention for layer 5...). The engine on the FPGA reads that list and runs it once per token. It hands the matrix math to the matrix unit (`mv_unit`), the small stuff like normalizing to the vector unit (`vec_unit`), attention to `attn_unit`, and picking the next word to the `sampler`. `sdram_ctrl` runs the SDRAM, and `host_link` and `uart` talk to the laptop over USB.

### The matrix unit

This is where most of the work happens. Each row of a weight matrix starts with a 16-bit multiplier and a shift, then an 8-bit scale for every group of 32 weights, then the weights themselves, packed 16 to a 64-bit word. Every time a word comes out of the SDRAM, 16 multipliers multiply the 16 weights by their inputs and add them up. Every 32 inputs, that sum gets multiplied by the group's scale and added to the row's total, and at the end of the row the total gets multiplied by the row's multiplier, shifted, rounded and clamped back to 16 bits. The inputs sit in a small RAM split into 16 lanes, so all 16 come out in the same clock.

### Running the SDRAM twice as fast

The SDRAM bus is only 32 bits wide, but the matrix unit wants 64 bits every clock, so at 54 MHz it was just sitting there waiting half the time. So I run the SDRAM controller at 108 MHz, which gives exactly one 64-bit word per 54 MHz clock. That took a reply from 7.6 s to 4.8 s, with the exact same replies.

Data crosses between the two clocks through an async FIFO. Its pointers cross in Gray code, where only one bit changes at a time, so if a pointer gets caught halfway through changing it's still only off by one at most.

The faster clock made reading the SDRAM a lot harder. At 108 MHz it needs a CAS latency of 3 instead of 2, and one clock is only 9.3 ns, so the data comes back almost a whole clock late and is only steady on the pins for part of it. I catch it in registers right at the pins, and the PLL can shift the SDRAM clock's phase to slide that window around. At power-up the controller tries every read latency and picks the middle of the ones that work, and for every new build I sweep the phase with `scripts/sdram_diag.py` and use the middle of the ones with zero errors.

### Other speedups

The board's USB chip only passes data to the laptop every few milliseconds, so waiting on the laptop between every word was almost half the reply time. I made the laptop ask for a whole reply at once, and now the board just keeps going. That got a reply from about 6 s to 5 s. Writing six candidates and running the picker later brought it to about 8 s.

### Fitting it in

The design fills about 99% of the FPGA (2,590 of 2,592 logic tiles after placement). nextpnr says 76% of the LUTs, but about 4,700 flip-flops each sit alone in a slot and block the LUT next to them. Timing actually has room (69 and 130 MHz against targets of 54 and 108), so placement is what limits it, and most seeds fail to place.

## Results

In the end it uses 2,590 of 2,592 logic tiles, 43 of 46 block RAMs, 35 of 48 multipliers and 8,038 KiB of the 8,188 KiB SDRAM. It writes a token in about 21.5 ms and a reply in about 8 s, and 14 of 14 test replies (plus 14 of 14 insults) come out identical to the CPU.

It can't get any bigger. Each extra layer needs another 448 KiB and there's only 150 KiB left. A TPU-style design wouldn't help either. Writing a word means reading every weight once, and the multipliers already keep up with the SDRAM, so they're waiting on memory, not math. Plus the FPGA is full anyway.

## Testing

`src/board.py` is the reference. It does the exact same integer math as the board, down to the rounding and the random numbers, so the same seed gives the same reply on the CPU and on the board. `scripts/sim.sh link|mv|engine` simulates the hardware and checks it against `src/board.py`, and `scripts/board_check.py --best` sends 14 messages to the board and the CPU and makes sure every reply matches. Every hardware change has to pass it.

The first time you run `chat.sh --board`, it uploads the model to the board (about a minute). After that it stays there until you unplug it.

## What's in the repo

The Python side is in `src/`: the reference model (`board.py`), packing, the board link, the chat program and the training code. The hardware is in `rtl/`, with the Tang Nano 20K parts in `rtl/board/` and the simulation tops in `rtl/sim/`. `tb/` has the cocotb testbenches that run the hardware in Verilator, and `tests/` has Python unit tests that need no weights, GPU or board. `scripts/` is for building, checking the board and training. The trained models are in `models/` (`pr_board.pkl.xz` is the one the board runs), the roast chats and tokenizer are in `data/`, and the tested bitstream is `bitstream/roastbot.fs`.
