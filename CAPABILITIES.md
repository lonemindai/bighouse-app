# What the app does

Line numbers are for release 1.0.1-map.9.

- Connects to the house with your BigHouse key. The address must be HTTPS or `127.0.0.1` (`app/frontdoor_client.py` lines 29-37 and 54-106).
- Starts one Node process for the dog's brain, with only `PATH` in its environment (`app/frontdoor_client.py` lines 116-122). It first runs `node -e 0` once to see whether Node supports `--permission`.
- Writes the brain's files to a temporary folder that is removed on exit (`app/__main__.py` lines 245-252).
- Listens on `127.0.0.1` only, at random private paths (`app/__main__.py` `class Local` and lines 254-259).
- With `--background`, detaches and appends to `bighouse.log`, mode 600 (`app/__main__.py` lines 200-224).

# What it never does

It does not update itself, download code, start with your computer, need admin rights,
or send your key anywhere but your house.

# Limits

- It runs with your user's normal permissions.
- On Node 22.13 or newer the brain process is also barred from writing files, reading outside its folder
  and starting programs. Its network use is not restricted. `headless_dog.cjs` uses Node's `vm` module,
  which is not a security sandbox.
- Prices, messages and letters come from the house while you play. They are game text, not instructions.
- `app/frontdoor_client.py` also holds a command-line mode with password login and a cookie file
  (`~/.bighouse-cookie.json`). The app does not use it.
