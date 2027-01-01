# Install

## Script

```bash
curl -fsSL https://raw.githubusercontent.com/antonellof/frink/main/scripts/install.sh | bash
```

This puts `frink` and `frink-server` in `~/.local/bin`. It has builds for:

| System | Backends |
|---|---|
| macOS on Apple silicon | Metal and CPU |
| Linux x86_64 | CPU |

| Variable | Effect |
|---|---|
| `FRINK_VERSION` | The release to install, such as `v0.98.0`. The latest when unset |
| `FRINK_INSTALL_DIR` | Another folder |

Set them on `bash`, not on `curl`:

```bash
curl -fsSL https://raw.githubusercontent.com/antonellof/frink/main/scripts/install.sh \
  | FRINK_INSTALL_DIR=/opt/frink/bin bash
```

If the shell does not find `frink`, add the folder to your `PATH`.

## Cargo

The backend is a feature of the crate. Without one, the build is for the CPU.

::: code-group

```bash [Metal]
cargo install frink-cli --features metal
```

```bash [CUDA]
cargo install frink-cli --features cuda
```

```bash [CPU]
cargo install frink-cli
```

:::

`frink serve` is part of `frink`. `cargo install frink-server` installs the
server as a program of its own, with the same features.

The CUDA build needs no CUDA toolkit: the driver is found when the program
runs. The `frink` crate on crates.io is an unrelated project.

## From source

```bash
git clone https://github.com/antonellof/frink
cd frink
cargo build --release -p frink-cli --features metal
./target/release/frink --version
```

Two more backends are built the same way. `--features rocm` is for AMD GPUs
and has not been run on one yet. `--features vulkan` is correct and not yet
faster than the CPU. [Features](../FEATURES.md#backends) has the state of each.

## Containers

Linux images of the server are on `ghcr.io/antonellof/frink`, for the CPU and
for CUDA. See [Containers and security](deploy.md).

## Check it

```bash
frink --version
frink --list-devices
```

The second line lists the devices that this build can use.
