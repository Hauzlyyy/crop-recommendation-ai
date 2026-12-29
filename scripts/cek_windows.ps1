# Jalankan di PowerShell untuk memeriksa Windows, WSL, dan VS Code.
Get-CimInstance Win32_OperatingSystem | Select-Object Caption, BuildNumber, OSArchitecture
Get-CimInstance Win32_ComputerSystem | Select-Object HypervisorPresent
wsl.exe --version
wsl.exe --status
wsl.exe --list --verbose
code --version
code --list-extensions | Select-String 'remote-wsl|ms-python|ms-toolsai'

