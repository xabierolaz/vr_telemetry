# S52 launcher: UnrealEditor 5.8 on the shared AirTraffic project, runs s52_ue_replay_driver.py, never saves.
# Requires the replay server (s50_replay_server.py) listening on 127.0.0.1:8080.
# Usage: powershell -File s52_run_ue.ps1 -Runs "M_20_1RR:authors_wire_lossless,M_20_1RR:authors_wire_GE_p15_TB1.03s_seed4242"
param([string]$Runs = "M_20_1RR:authors_wire_lossless,M_20_1RR:authors_wire_GE_p15_TB1.03s_seed4242")
$ue = "D:\Epic Games\UE_5.8\Engine\Binaries\Win64\UnrealEditor.exe"
$proj = "D:\Deep-AeroTwin-UE57-Test\Unreal\AirTraffic.uproject"
$script = Join-Path $PSScriptRoot "s52_ue_replay_driver.py"
$env:PB_U_OUT = "D:\UPNA\papers\vrih_pipeline_b\local_data\evidence_20261028\U"
$env:PB_U_RUNS = $Runs
$env:PORCE_UNREAL_TWIN_ENABLE = "1"
New-Item -ItemType Directory -Force $env:PB_U_OUT | Out-Null
$args = @($proj, "-ExecCmds=`"py $script`"", "-nosplash", "-NoSound", "-log", "-unattended", "-ResX=1600", "-ResY=900",
          "-ini:EditorPerProjectUserSettings:[/Script/UnrealEd.EditorLoadingSavingSettings]:bAutoSaveEnable=False",
          "-ini:EditorPerProjectUserSettings:[/Script/UnrealEd.EditorPerformanceSettings]:bThrottleCPUWhenNotForeground=False")
$p = Start-Process -FilePath $ue -ArgumentList $args -PassThru
"started pid $($p.Id)"
$p.WaitForExit(7200000) | Out-Null
"exit code $($p.ExitCode)"
