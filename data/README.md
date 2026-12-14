# Dataset Setup (`data/`)

This repository **redistributes no datasets, raw CSV extracts, or APK files**. Everything inside `data/` except this `README.md` is ignored via [`.gitignore`](../.gitignore).

## Fetching KronoDroid

Clone the upstream [KronoDroid repository](https://github.com/aleguma/kronodroid) into `data/kronodroid`:

```powershell
git clone --depth 1 https://github.com/aleguma/kronodroid.git data/kronodroid
```

The benchmark reads pre-extracted static feature archives (`real_device/real_malware_v1.zip`). Upstream data are subject to KronoDroid's own license and terms; please cite the dataset paper (Guerra-Manzanares et al., *Computers & Security* 110, 2021).
