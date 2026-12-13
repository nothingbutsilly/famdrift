# Dataset Setup (`data/`)

This repository **redistributes no datasets, raw CSV extracts, or APK files**. All downloaded files under `data/` (everything except this `README.md`) are gitignored via [`.gitignore`](../.gitignore).

## Fetching KronoDroid

Clone the upstream [KronoDroid repository](https://github.com/aleguma/kronodroid) into `data/kronodroid`:

```powershell
git clone --depth 1 https://github.com/aleguma/kronodroid.git data/kronodroid
```

The analysis scripts read pre-extracted static feature archives (`real_device/real_malware_v1.zip`, and `emulator/emu_malware_v1.zip` for raw schema inspection only). Upstream data are subject to KronoDroid's own license and terms; please cite the original dataset paper (Guerra-Manzanares et al., *Computers & Security* 110, 2021).
