#Requires -Version 7.6
<#
.SYNOPSIS
  Build an exact -Commit, sign, locally accept and publish one MSIX to ECS.
.EXAMPLE
  .\scripts\deploy-ecs.ps1 -WhatIf
.EXAMPLE
  .\scripts\deploy-ecs.ps1
.EXAMPLE
  .\scripts\deploy-ecs.ps1 -Output 'D:\repo\deliverables\work\ecs-deploy-20261105-221733-b7667f08'
.EXAMPLE
  .\scripts\deploy-ecs.ps1 -NewRun
.EXAMPLE
  .\scripts\deploy-ecs.ps1 -SetupOnly
.EXAMPLE
  .\scripts\deploy-ecs.ps1 -UpdateSetup
.EXAMPLE
  .\scripts\deploy-ecs.ps1 -VerifyPublicDownload
.EXAMPLE
  .\scripts\deploy-ecs.ps1 -Commit eede5238816caa515089f99c558964fe6adec2e9
.EXAMPLE
  .\scripts\deploy-ecs.ps1 -Latest -BuildMode Prod -VerifyPublicDownload
.EXAMPLE
  pwsh.exe -NoProfile -ExecutionPolicy Bypass -File 'D:\repo\semantier-runtime\hermes-agent\scripts\deploy-ecs.ps1' -WhatIf
  If Windows blocks this unsigned network-source script before it starts, use this process-scoped launch.
.DESCRIPTION
  Omitting -BuildMode selects an express local build and install.
  Use -BuildMode Prod for full verification and acceptance. Timings use checkpoints.jsonl.
  Run in an interactive Windows PowerShell session as the installing user.
  Native SSH/SFTP use the publisher key and the ECS username from the deliverables .env. Secrets
  are never embedded in this script. The single-MSIX operator composes a small
  stdlib metadata transaction and scoped WSL OSS IO; no second controller or release database,
  split packages, bundles, ZIPs, or CH2/R2 operations.
  -LocalProfileBackup keeps this LocalOnly Prod install's full backup in private LocalApplicationData.
  -BuildOnly with -Commit stops after the unsigned package build: no signing, install or publication.
  -SkipLocalInstall signs and publishes without touching the installed app/profile; local acceptance is explicitly skipped.
  -PreflightOnly with the pinned OSS publish-only options checks release readiness
  without reserving a version, building, signing, uploading or installing.
  -ChannelRecoveryMsix binds the signed ECS predecessor separately when a local pilot is newer than the published channel.
  -ToolingQualification <signed JSON> allows only the versioned same-run v129 tooling transition.
  The detached <JSON>.p7s must be signed by the pinned release authority; saved inputs stay immutable.
  Local Prod and unsigned Prod reuse an exclusive desktop-native-x64\source checkout.
  Other modes use <selected Output>\source. Both share Hermes Git objects.
  -Latest consumes source already published by WSL: native Git fetches origin/main,
  fast-forwards Runtime only, and checks out the exact Hermes gitlink. Dirty or
  divergent Windows source is preserved and refused for WSL reconciliation.
  Windows source synchronization never stages, commits, merges divergently or pushes.
  -Latest -WhatIf is read-only. If syncing changes this script, re-run it to load the new operator.
  -LocalSetup builds a signed semantier-setup-ch0.exe for the single adjacent MSIX; never uploads.
  -SetupOnly builds/reuses and publishes Setup in its own ecs-setup-* run.
  -UpdateSetup forces a new Setup build; neither mode builds or installs MSIX.
  Routine MSIX releases require an already compatible signed Setup on OSS.
  Signed Setup and Desktop read cloud.semantier.cn metadata and exact pinned
  OSS bytes. -OssRuntimeRoot selects matching WSL source/credentials; native Git
  stays on Windows. -OssSetupQualification authorizes one retained Setup-driven
  full candidate download before pointer activation; no native update is implied.
  A local result.json is evidence of this invocation, not a publication journal.
  Default reruns resume the latest matching incomplete checkpointed run. Use
  -Output to select a run explicitly, or -NewRun to start fresh. Successful
  stages and progress are recorded in the single append-only checkpoints.jsonl.
#>
[CmdletBinding(SupportsShouldProcess=$true, ConfirmImpact='Low')]
param(
  [string]$Msix = 'D:\repo\deliverables\release\SemantierAgent-0.0.86-win-x64.msix',
  [string]$ExpectedInputSha256 = '416d715b00abc184a670e3c9e789a9baf18bd6996c47c20c67c05a7efb124ac7',
  [string]$SourceCommit = '5e9b6d5bd9025b9c64a28ae14243068e0125c3c0',
  [string]$Version = '0.0.86.0',
  [string]$BuildId = '7a76c0b5c57d4845a29ca56e429ed2c1',
  [string]$Thumbprint = '57BF15739B4AA447842EAF388856A01B4E5029FF',
  [string]$SshTarget = 'root@123.57.184.194',
  [string]$IdentityFile = (Join-Path $HOME '.ssh/semantier_ecs_publish'),
  [string]$RemoteRoot = '/opt/semantier-client-distribution/channel1-storage-root/releases',
  [string]$PublicBase = 'https://cloud.semantier.cn',
  [string]$OssRuntimeRoot = '/home/chris/repo/semantier-runtime',
  [string]$OssWslDistro = 'Ubuntu-22.04',
  [switch]$OssSetupQualification,
  [switch]$OssCacheOnlyRecovery,
  [string]$OssPreviousSetupSha256 = '',
  [string]$SupersededBuildOutput = '',
  [string]$UserProfile = "$env:LOCALAPPDATA\hermes-semantier-acceptance",
  [string]$Output = ('D:\repo\deliverables\work\ecs-deploy-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '-' + [Guid]::NewGuid().ToString('N').Substring(0,8)),
  [string]$SetupExe = 'D:\repo\deliverables\cache\ecs-setup\semantier-setup-ch1.exe',
  [string]$SignTool = 'C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64\signtool.exe',
  [string]$Node = '',
  [string]$Repository = '',
  [ValidatePattern('^[a-f0-9]{40}$')][string]$ExpectedRuntimeCommit,
  [string]$CredentialsEnv = '',
  [string]$TimestampUrl = 'http://timestamp.digicert.com',
  [Alias('PrepareOnly')][switch]$LocalOnly,
  [switch]$LocalProfileBackup,
  [switch]$RebuildLocalVersion,
  [switch]$BuildOnly,
  [switch]$SkipLocalInstall,
  [switch]$DesktopOnly,
  [string]$BuildSource = '',
  [switch]$SkipOldCleanup,
  [switch]$NewRun,
  [switch]$ResumeSigned,
  [string]$RetireRollbackBuild = '',
  [string]$RetireRollbackSha256 = '',
  [switch]$SetupOnly,
  [switch]$LocalSetup,
  [switch]$UpdateSetup,
  [switch]$VerifyPublicDownload,
  [switch]$Latest,
  [string]$NativeUpdateFrom = '',
  [switch]$FirstChannel1Head,
  [string]$ExpectedIncumbentChannelSha256 = '',
  [switch]$NativePublishOnly,
  [switch]$ForwardOnly,
  [string]$ExpectedVersion = '',
  [string]$ExpectedChannelSha256 = '',
  [string]$RecoveryMsix = '',
  [string]$ChannelRecoveryMsix = '',
  [string]$NativeUserData = '',
  [string]$ProfileSampleManifest = '',
  [string]$CriticalFileManifest = '',
  [string]$Commit = '',
  [string]$ToolingQualification = '',
  [string]$ToolingContinuation = '',
  [string]$BuildCache = 'D:\repo\deliverables\cache\desktop-inputs',
  [string]$LocalBuildWorkRoot = '', # Explicit alternate local Prod work root
  [string]$BuildPython = '',
  [string]$AcceptanceNodeModules = '',
  [string]$ElectronDist = '',
  [string]$VersionState = 'D:\repo\semantier-agent-build-version.json',
  [ValidateSet('Beta','Prod')][string]$BuildMode = 'Prod',
  [switch]$PreflightOnly
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
if($PSBoundParameters.ContainsKey('LocalBuildWorkRoot')){
  if(!$LocalBuildWorkRoot -or !$PSBoundParameters.ContainsKey('Output') -or !$PSBoundParameters.ContainsKey('BuildMode') -or
     !$LocalOnly -or $BuildMode -cne 'Prod' -or $Commit -cnotmatch '^[a-f0-9]{40}$' -or
     $BuildOnly -or $DesktopOnly -or $SetupOnly -or $UpdateSetup -or $LocalSetup -or $PreflightOnly -or
     $Latest -or $ResumeSigned -or $NativePublishOnly -or $NativeUpdateFrom -or $FirstChannel1Head -or $ForwardOnly -or
     $SkipLocalInstall -or $RetireRollbackBuild -or $RetireRollbackSha256 -or $SupersededBuildOutput -or
     $PSBoundParameters.ContainsKey('Msix')){
    throw 'LocalBuildWorkRoot requires explicit LocalOnly Prod exact commit and Output; no publication, setup or superseded inputs.'
  }
}
$script:ossSession=$null
$ExpressLocalUpdate=!$PSBoundParameters.ContainsKey('BuildMode')
if($LocalProfileBackup -and ($ExpressLocalUpdate -or !$LocalOnly -or $BuildMode -cne 'Prod' -or $BuildOnly -or
   $SkipLocalInstall -or $DesktopOnly -or $SetupOnly -or $LocalSetup -or $UpdateSetup -or $PreflightOnly -or
   $NativePublishOnly -or $NativeUpdateFrom -or $FirstChannel1Head -or $ResumeSigned -or $ForwardOnly)){
  throw '-LocalProfileBackup requires an explicit -LocalOnly -BuildMode Prod application install.'
}
if($ExpressLocalUpdate){$LocalOnly=$true}
if($RebuildLocalVersion -and (!$ExpressLocalUpdate -or !$ExpectedVersion -or !$Commit)){throw 'RebuildLocalVersion requires express local mode, an exact commit and ExpectedVersion.'}
if($ExpressLocalUpdate -and (!$LocalOnly -or $BuildMode -cne 'Prod' -or $BuildOnly -or $DesktopOnly -or $SetupOnly -or $LocalSetup -or $UpdateSetup -or $NativePublishOnly -or $PreflightOnly -or $Latest -or $ResumeSigned -or $RetireRollbackBuild -or $NativeUpdateFrom -or $FirstChannel1Head)){
  throw 'This operation requires an explicit -BuildMode. The default is an express local application install.'
}
if($ElectronDist){
  $pinnedOssBuild=$NativePublishOnly -and $SkipLocalInstall -and $OssSetupQualification -and
    $NativeUpdateFrom -and !$ForwardOnly -and $ExpectedRuntimeCommit -and $PSBoundParameters.ContainsKey('BuildMode')
  if(!$Commit -or (!$LocalOnly -and !$pinnedOssBuild) -or $BuildMode -cne 'Prod' -or
     $ResumeSigned -or $Latest -or $SetupOnly -or $LocalSetup -or $UpdateSetup){
    throw '-ElectronDist requires a pinned Prod local build or a Runtime-pinned, non-installing Prod OSS build.'
  }
}
if($OssCacheOnlyRecovery -and (!$OssSetupQualification -or !$NativePublishOnly -or !$SkipLocalInstall -or $Commit -or $ResumeSigned -or $BuildMode -cne 'Prod' -or !$PSBoundParameters.ContainsKey('Output'))){throw 'Cache-only recovery requires the original explicit fixed-input Prod OSS publish-only run'}
if($OssSetupQualification -and $VerifyPublicDownload){throw 'The one full OSS transfer is owned by Setup; standalone full download is forbidden.'}
$identity = 'Semantier.Agent.Acceptance'
$publisher = 'CN=Semantier Technology, O=Semantier Technology'
$utf8 = New-Object Text.UTF8Encoding($false)
$script:statusClock = [Diagnostics.Stopwatch]::StartNew()
$script:milestoneClock = [Diagnostics.Stopwatch]::StartNew()
$script:statusLog = $null
$script:ExplicitSshTarget = $PSBoundParameters.ContainsKey('SshTarget')
$script:ExplicitBuildId = $PSBoundParameters.ContainsKey('BuildId')
$script:releaseEnvironment = @{}
$script:sourceLease = $null
$script:retainedLease = $null
$script:sourceOwner = $null
$script:preserveResult = $false
$script:sourceRecreated = $false
$script:nativePreflight=$null
$script:SourceBinding=$null
$script:qualifiedTooling=$null
function Assert-NativeReleaseOptions {
  if($ForwardOnly -and (!$NativeUpdateFrom -or !$OssSetupQualification -or $FirstChannel1Head -or
      $Commit -or $ResumeSigned -or $RecoveryMsix -or $ChannelRecoveryMsix -or $OssCacheOnlyRecovery -or $SupersededBuildOutput -or
      $ExpectedInputSha256 -cnotmatch '^[a-f0-9]{64}$' -or $Version -cne $ExpectedVersion)){
    throw 'ForwardOnly requires a pinned, already signed MSIX and the existing OSS channel in Prod publish-only mode.'
  }
  if($FirstChannel1Head){
    if(!$PreflightOnly -or !$NativePublishOnly -or !$SkipLocalInstall -or !$OssSetupQualification -or $BuildMode -cne 'Prod' -or
      $NativeUpdateFrom -or $RecoveryMsix -or $ChannelRecoveryMsix -or $Latest -or $BuildOnly -or $LocalOnly -or $DesktopOnly -or
      $SetupOnly -or $LocalSetup -or $UpdateSetup -or $ResumeSigned -or $OssCacheOnlyRecovery -or
      $Commit -cnotmatch '^[a-f0-9]{40}$' -or $ExpectedVersion -cnotmatch '^[0-9]+\.[0-9]+\.[0-9]+\.0$' -or
      $ExpectedChannelSha256 -cnotmatch '^[a-f0-9]{64}$' -or $ExpectedIncumbentChannelSha256 -cnotmatch '^[a-f0-9]{64}$' -or
      $ExpectedChannelSha256 -ceq $ExpectedIncumbentChannelSha256 -or
      $RemoteRoot -cnotmatch '^/opt/semantier-client-distribution/channel1-[a-z0-9-]+/releases$' -or
      $RemoteRoot -ceq '/opt/semantier-client-distribution/channel1-storage-root/releases'){
      throw 'First Channel 1 preflight requires a distinct fresh root, both pointer hashes, exact source/version and read-only Prod publish-only mode.'
    }
    return
  }
  if($ExpectedIncumbentChannelSha256){throw 'Incumbent channel SHA256 applies only to first Channel 1 preflight.'}
  if(!$NativeUpdateFrom){if($ChannelRecoveryMsix){throw 'ChannelRecoveryMsix requires native publish-only mode'};return}
  if(!$NativePublishOnly -or $BuildMode -cne 'Prod' -or !$SkipLocalInstall -or $Latest -or $BuildOnly -or $LocalOnly -or
     $DesktopOnly -or $SetupOnly -or $LocalSetup -or $UpdateSetup -or ($PreflightOnly -and !$OssSetupQualification)){
    throw 'Native release requires NativePublishOnly, explicit Prod, SkipLocalInstall and exact source; incompatible release modes are forbidden.'
  }
  if(($Commit -cnotmatch '^[a-f0-9]{40}$' -and (!$NativePublishOnly -or $SourceCommit -cnotmatch '^[a-f0-9]{40}$')) -or $ExpectedChannelSha256 -cnotmatch '^[a-f0-9]{64}$' -or
     $NativeUpdateFrom -cnotmatch '^(?:0|[1-9][0-9]{0,4})(?:\.(?:0|[1-9][0-9]{0,4})){3}$' -or $ExpectedVersion -cnotmatch '^(?:0|[1-9][0-9]{0,4})(?:\.(?:0|[1-9][0-9]{0,4})){3}$' -or
     [Version]$ExpectedVersion -le [Version]$NativeUpdateFrom -or (!$ForwardOnly -and !$RecoveryMsix -and (!$OssSetupQualification -or !$ChannelRecoveryMsix)) -or
     (!$OssSetupQualification -and (!$NativeUserData -or !$ProfileSampleManifest -or !$CriticalFileManifest))){throw 'Native release requires bound baseline/target, pointer SHA256, recovery package, user data and profile manifests.'}
}
function Get-ProfileFileHolders([string[]]$Files) {
  if(-not ('SemantierProfileLocks' -as [type])) {
    Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
using System.Collections.Generic;
public static class SemantierProfileLocks {
  [StructLayout(LayoutKind.Sequential)] public struct UniqueProcess { public int pid; public System.Runtime.InteropServices.ComTypes.FILETIME started; }
  [StructLayout(LayoutKind.Sequential, CharSet=CharSet.Unicode)] public struct ProcessInfo {
    public UniqueProcess process;
    [MarshalAs(UnmanagedType.ByValTStr, SizeConst=256)] public string app;
    [MarshalAs(UnmanagedType.ByValTStr, SizeConst=64)] public string service;
    public int type; public uint status; public uint session; [MarshalAs(UnmanagedType.Bool)] public bool restartable;
  }
  [DllImport("rstrtmgr.dll", CharSet=CharSet.Unicode)] static extern int RmStartSession(out uint handle, int flags, System.Text.StringBuilder key);
  [DllImport("rstrtmgr.dll")] static extern int RmEndSession(uint handle);
  [DllImport("rstrtmgr.dll", CharSet=CharSet.Unicode)] static extern int RmRegisterResources(uint handle, uint count, string[] files, uint apps, IntPtr processes, uint services, IntPtr names);
  [DllImport("rstrtmgr.dll")] static extern int RmGetList(uint handle, out uint needed, ref uint count, [In, Out] ProcessInfo[] info, ref uint reasons);
  public static ProcessInfo[] Find(string[] files) {
    uint h; int rc=RmStartSession(out h,0,new System.Text.StringBuilder(33));
    if(rc!=0) throw new System.ComponentModel.Win32Exception(rc);
    try {
      rc=RmRegisterResources(h,(uint)files.Length,files,0,IntPtr.Zero,0,IntPtr.Zero);
      if(rc!=0) throw new System.ComponentModel.Win32Exception(rc);
      uint needed, count=0, reasons=0;
      rc=RmGetList(h,out needed,ref count,null,ref reasons);
      if(rc==0) return new ProcessInfo[0];
      if(rc!=234) throw new System.ComponentModel.Win32Exception(rc);
      for(int retry=0;retry<3;retry++) {
        count=needed; var list=new ProcessInfo[count];
        rc=RmGetList(h,out needed,ref count,list,ref reasons);
        if(rc==0) { Array.Resize(ref list,(int)count); return list; }
        if(rc!=234) throw new System.ComponentModel.Win32Exception(rc);
      }
      throw new InvalidOperationException("Profile holder list changed repeatedly.");
    } finally { RmEndSession(h); }
  }
}
'@
  }
  foreach($file in $Files) {
    foreach($holder in [SemantierProfileLocks]::Find(@($file))) {
      $ticks=([long]$holder.process.started.dwHighDateTime -shl 32) -bor ([long]$holder.process.started.dwLowDateTime -band 0xffffffffL)
      [pscustomobject]@{Id=$holder.process.pid; Started=[DateTime]::FromFileTimeUtc($ticks)}
    }
  }
}
function Stop-ProfileBrowserHolders([string]$ProfilePath) {
  $locked=@(Get-ChildItem -LiteralPath $ProfilePath -Recurse -File | Where-Object {
    $_.FullName -match '[\\/]browser-profile[\\/]' -and $_.Length -ge 0
  } | Where-Object {
    try { $stream=[IO.File]::Open($_.FullName,'Open','Read','None'); $stream.Dispose(); $false } catch [IO.IOException] { $true }
  } | ForEach-Object { $_.FullName })
  $holders=@(Get-ProfileFileHolders $locked | Sort-Object Id -Unique)
  $browsers=@()
  foreach($holder in $holders) {
    $process=Get-Process -Id $holder.Id -ErrorAction SilentlyContinue
    if(!$process) { continue }
    if($process.ProcessName -notin @('msedge','chrome','chromium','brave') -or $process.StartTime.ToUniversalTime() -ne $holder.Started) {
      throw "Profile file held by process $($holder.Id); close it and retry."
    }
    $browsers+= $process
  }
  foreach($process in $browsers) {
    if($process.HasExited) { continue }
    Report-Status "Stopping browser process $($process.Id) holding a selected profile file."
    Stop-Process -Id $process.Id -Force -ErrorAction Stop
    $process.WaitForExit()
  }
  return $holders.Count
}
function Set-ReleaseEnvironment([string]$Name,[string]$Value) {
  if(!$script:releaseEnvironment.ContainsKey($Name)){$script:releaseEnvironment[$Name]=[Environment]::GetEnvironmentVariable($Name,'Process')}
  [Environment]::SetEnvironmentVariable($Name,$Value,'Process')
}
function Assert-LocalWindowsPath([string]$Path) {
  if(!$Path -or ![IO.Path]::IsPathRooted($Path)){throw 'Build paths must be absolute local Windows paths.'}
  $full=[IO.Path]::GetFullPath($Path)
  $drive=New-Object IO.DriveInfo([IO.Path]::GetPathRoot($full))
  if($full.StartsWith('\\') -or $drive.DriveType -ne [IO.DriveType]::Fixed){throw 'Build staging, tools and output must be on a local fixed Windows drive.'}
  return $full
}
function Get-ElectronDistributionIdentity([string]$Path,[string]$ExpectedVersion) {
  $root=Assert-LocalWindowsPath $Path
  if(!(Test-Path -LiteralPath $root -PathType Container)){throw 'Custom Electron distribution directory is unavailable.'}
  if((Get-Item -LiteralPath $root -Force).Attributes -band [IO.FileAttributes]::ReparsePoint){throw 'Custom Electron distribution root cannot be a reparse point.'}
  $entries=@(Get-ChildItem -LiteralPath $root -Force -Recurse)
  if(@($entries | Where-Object {$_.Attributes -band [IO.FileAttributes]::ReparsePoint}).Count){throw 'Custom Electron distribution cannot contain reparse points.'}
  foreach($relative in @('electron.exe','resources.pak','chrome_100_percent.pak','v8_context_snapshot.bin','icudtl.dat','locales\en-US.pak','resources\default_app.asar')){
    if(!(Test-Path -LiteralPath (Join-Path $root $relative) -PathType Leaf)){throw "Custom Electron distribution is incomplete: $relative"}
  }
  $executable=Join-Path $root 'electron.exe'
  $fileVersion=[Diagnostics.FileVersionInfo]::GetVersionInfo($executable).ProductVersion
  if($fileVersion -cne $ExpectedVersion){throw "Custom Electron version $fileVersion differs from the source's pinned $ExpectedVersion."}
  $files=@(Get-ChildItem -LiteralPath $root -File -Force -Recurse | Sort-Object { $_.FullName.Substring($root.TrimEnd('\').Length+1).Replace('\','/') } | ForEach-Object {
    [ordered]@{path=$_.FullName.Substring($root.TrimEnd('\').Length+1).Replace('\','/');sha256=(Hash $_.FullName)}
  })
  if(!$files.Count){throw 'Custom Electron distribution is empty.'}
  $canonical=ConvertTo-Json -InputObject $files -Depth 4 -Compress
  $bytes=[Text.UTF8Encoding]::new($false).GetBytes($canonical)
  $algorithm=[Security.Cryptography.SHA256]::Create()
  try{$treeSha=[Convert]::ToHexString($algorithm.ComputeHash($bytes)).ToLowerInvariant()}finally{$algorithm.Dispose()}
  return [ordered]@{path=$root;version=$fileVersion;electronSha256=(Hash $executable);treeSha256=$treeSha;fileCount=$files.Count}
}
function Get-EcsSshUsername([string]$Path) {
  if(!$Path){return $null}
  $login=$null
  foreach($line in [IO.File]::ReadLines($Path)){
    if($line -cnotmatch '^\s*(?:export\s+)?ALI_ECS_SSH_USERNAME\s*='){continue}
    if($login -or $line -cnotmatch '^\s*(?:export\s+)?ALI_ECS_SSH_USERNAME\s*=\s*(["'']?)([A-Za-z_][A-Za-z0-9_.-]*)\1\s*(?:#.*)?$'){throw 'Invalid or duplicate ECS username'}
    $login=$Matches[2]
  }
  return $login
}
function Get-EcsSshOptions {
  return @('-i',$IdentityFile,'-o','IdentitiesOnly=yes','-o','IdentityAgent=none','-o','PreferredAuthentications=publickey','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=yes','-o','ServerAliveInterval=15','-o','ServerAliveCountMax=3')
}
function Assert-ExecutionPolicyPreflight {
  $effective=Get-ExecutionPolicy
  $policies=@(Get-ExecutionPolicy -List)
  $managed=@($policies | Where-Object {$_.Scope -in @('MachinePolicy','UserPolicy') -and $_.ExecutionPolicy -ne 'Undefined'})
  if($effective -in @('Restricted','AllSigned')){
    if($managed.Count){throw "Execution policy $effective is enforced by Group Policy. Use administrator-approved signed build scripts; this operator cannot override managed policy."}
    throw "Execution policy $effective can block unsigned build helpers. Relaunch with: pwsh.exe -NoProfile -ExecutionPolicy Bypass -File '$PSCommandPath' (append the same build arguments). Persistent CurrentUser Bypass is an explicit user choice; this script never sets it."
  }
  Report-Status ("Execution-policy preflight: {0}; persistent policy unchanged." -f $effective)
  if($effective -eq 'RemoteSigned'){
    Report-Status "Use the pinned local Git for Windows checkout for native builds. Verify the script origin and effective signing policy before running build helpers."
  }
}
function Get-ReleaseDirectoryVersion([string]$Path) {
  if((Split-Path -Leaf $Path) -cmatch '^SemantierAgent-((?:0|[1-9][0-9]{0,4})(?:\.(?:0|[1-9][0-9]{0,4})){3})$'){
    $version=[Version]$Matches[1]
    if(@($version.Major,$version.Minor,$version.Build,$version.Revision | Where-Object {$_ -gt 65535}).Count -eq 0){return $version}
  }
}
function Test-DeploymentDirectoryName([string]$Path) {
  return (Split-Path -Leaf $Path) -cmatch '^ecs-deploy-\d{8}-\d{6}-[a-f0-9]{8}$' -or [bool](Get-ReleaseDirectoryVersion $Path)
}
function Get-DeploymentPath([string]$Run,[string]$Relative) {
  if(!(Get-ReleaseDirectoryVersion $Run)){return (Join-Path $Run $Relative)}
  $group=switch -Regex ($Relative) {
    '^(source(?:-residue)?(?:[\\/]|$)|\.)' {break}
    '^(desktop-(?:check-)?job|native-toolchain-preflight|sdk-preflight\.vcxproj|unsigned\.msix|setup-build)(?:[\\/]|$)' {'packaging';break}
    '^(SemantierAgent\.msix(?:\.sha256)?|setup-download|[^\\/]+\.exe)(?:[\\/]|$)' {'product';break}
    default {'records'}
  }
  if($group){return (Join-Path (Join-Path $Run $group) $Relative)}
  return (Join-Path $Run $Relative)
}
function Get-LocalProfileBackupRoot {
  $local=Assert-LocalWindowsPath ([Environment]::GetFolderPath('LocalApplicationData'))
  return (Join-Path $local 'SemantierAgent-ProfileBackups')
}
function Get-ProfileBackupPath([string]$Run) {
  if(!$LocalProfileBackup){return (Get-DeploymentPath $Run 'profile-backup')}
  if(!(Test-DeploymentDirectoryName $Run)){throw 'Local profile backup requires an approved deployment run name.'}
  $base=Get-LocalProfileBackupRoot
  $path=Join-Path $base (Split-Path -Leaf $Run)
  $paths=@($base,$Run,$UserProfile)
  for($i=0;$i -lt $paths.Count;$i++){
    $full=Assert-LocalWindowsPath $paths[$i]
    if($full.TrimEnd('\') -ine $paths[$i].TrimEnd('\') -or $full -match '([. ](?:\\|$)|~\d+|^.{2}.*:)'){
      throw 'Local profile backup requires canonical paths.'
    }
    Assert-NoReparseAncestor $full
    $paths[$i]=$full.TrimEnd('\')+'\'
    for($j=0;$j -lt $i;$j++){
      if($paths[$i].StartsWith($paths[$j],[StringComparison]::OrdinalIgnoreCase) -or
         $paths[$j].StartsWith($paths[$i],[StringComparison]::OrdinalIgnoreCase)){throw 'Local profile backup paths overlap.'}
    }
  }
  Assert-NoReparseAncestor $path
  return $path
}
function Get-DeploymentBinding([string]$Run) {
  $fields=$bindingFields
  if($LocalProfileBackup){$fields+=[ordered]@{output=$Run;profileBackup=(Get-ProfileBackupPath $Run)}}
  return ($fields | ConvertTo-Json -Compress)
}
function Assert-PrivateProfileDirectory([string]$Path) {
  Assert-NoReparseAncestor $Path
  $sid=[Security.Principal.WindowsIdentity]::GetCurrent().User.Value
  $acl=Get-Acl -LiteralPath $Path
  if(!(Test-Path -LiteralPath $Path -PathType Container) -or !$acl.AreAccessRulesProtected -or
     $acl.GetOwner([Security.Principal.SecurityIdentifier]).Value -cne $sid){throw 'Local profile backup requires a private, user-owned directory.'}
  foreach($rule in $acl.GetAccessRules($true,$true,[Security.Principal.SecurityIdentifier])){
    if($rule.AccessControlType -eq 'Allow' -and $rule.IdentityReference.Value -cnotin @($sid,'S-1-5-18','S-1-5-32-544')){
      throw 'Local profile backup directory has foreign access.'
    }
  }
}
function Assert-LocalProfileSource {
  # The live profile can change while the installer is stopped or running.
  Assert-NoReparseAncestor $UserProfile
  if((Test-Path -LiteralPath $UserProfile) -and
     (Get-ChildItem -LiteralPath $UserProfile -Force -Recurse -Attributes ReparsePoint | Select-Object -First 1)){
    throw 'Reparse point in profile source.'
  }
}
function Assert-LocalProfileBackupCheckpoint($Saved) {
  $path=Get-ProfileBackupPath $Output
  $base=Split-Path -Parent $path
  if(Test-Path -LiteralPath $base){Assert-PrivateProfileDirectory $base}
  if($Saved -and ($Saved.binding -cne $script:runBinding -or $Saved.receipt.profileBackup -cne $path -or
     $Saved.receipt.plan.profileBackup -cne $path -or $Saved.receipt.plan.output -cne $Output -or
     $Saved.receipt.plan.sourceCommit -cne $SourceCommit -or $Saved.receipt.plan.version -cne $Version)){
    throw 'Local profile backup checkpoint binding mismatch.'
  }
  $inventory=Get-DeploymentPath $Output 'profile-files.json'
  foreach($item in @($inventory,($inventory+'.tmp'),($inventory+'.previous'))){
    Assert-NoReparseAncestor $item
    if((Test-Path -LiteralPath $item) -and (Get-Item -LiteralPath $item -Force).LinkType){throw 'Linked profile inventory refused.'}
  }
  if($Saved -and $Saved.completed.PSObject.Properties['backup']){
    Assert-PrivateProfileDirectory $path
    if(Get-ChildItem -LiteralPath $path -Force -Recurse -Attributes ReparsePoint | Select-Object -First 1){throw 'Reparse point in local profile backup.'}
    if((Hash $inventory) -cne $Saved.receipt.profileInventorySha256){throw 'Local profile inventory changed.'}
  } elseif($Saved -and ($Saved.completed.PSObject.Properties['installed'] -or $Saved.completed.PSObject.Properties['local'])){
    throw 'Local install checkpoint lacks its profile backup.'
  } elseif(Test-Path -LiteralPath $path){
    throw 'Local profile backup already exists without a completed backup checkpoint. Preserve it for review.'
  }
  Assert-LocalProfileSource
}
function New-LocalProfileBackup {
  $path=Get-ProfileBackupPath $Output
  $base=Split-Path -Parent $path
  # Reuse the installed-acceptance owner to apply a protected DACL at creation.
  $owner=Join-Path $Repository 'apps\desktop\scripts\native-package-update.ps1'
  $create="`$ErrorActionPreference='Stop'; . '"+$owner.Replace("'","''")+"'; `$sid=[Security.Principal.WindowsIdentity]::GetCurrent().User.Value; "
  foreach($dir in @($base,$path)){
    if($dir -eq $base -and (Test-Path -LiteralPath $dir)){Assert-PrivateProfileDirectory $dir;continue}
    $create+="New-NativeOwnedDirectory '"+$dir.Replace("'","''")+"' `$sid; "
  }
  Run (Join-Path $env:WINDIR 'System32\WindowsPowerShell\v1.0\powershell.exe') @('-NoProfile','-NonInteractive','-EncodedCommand',[Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($create)))
  Assert-PrivateProfileDirectory $base
  Assert-PrivateProfileDirectory $path
}
function Initialize-DeploymentDirectory([string]$Run) {
  Assert-NoReparseAncestor $Run
  if(!(Test-Path -LiteralPath $Run)){New-Item -ItemType Directory -Path $Run | Out-Null}
  if(Get-ReleaseDirectoryVersion $Run){
    foreach($name in @('packaging','product','records','baseline')){
      $path=Join-Path $Run $name
      Assert-NoReparseAncestor $path
      if(!(Test-Path -LiteralPath $path)){New-Item -ItemType Directory -Path $path | Out-Null}
      elseif(!(Test-Path -LiteralPath $path -PathType Container)){throw 'Release layout path is not a directory.'}
    }
  }
}

function Initialize-ReleasePaths {
  Assert-ExecutionPolicyPreflight
  if([Environment]::OSVersion.Platform -ne [PlatformID]::Win32NT){throw 'Run on native Windows.'}
  foreach($name in @('GIT_DIR','GIT_WORK_TREE','GIT_COMMON_DIR','GIT_OBJECT_DIRECTORY','GIT_ALTERNATE_OBJECT_DIRECTORIES','GIT_INDEX_FILE')){
    if([Environment]::GetEnvironmentVariable($name,'Process')){throw ('Clear Git repository override before building: '+$name)}
  }
  if($env:SEMANTIER_WSL_GIT_DISTRO){throw 'Clear SEMANTIER_WSL_GIT_DISTRO; WSL Git is not supported by this workflow.'}
  if(!$Repository){$script:Repository=Split-Path -Parent $PSScriptRoot}
  $null=Assert-LocalWindowsPath $Repository
  Assert-NoReparseAncestor $Repository
  $script:Repository=(Resolve-Path -LiteralPath $Repository -ErrorAction Stop).ProviderPath.TrimEnd('\','/')
  if(!(Test-Path -LiteralPath (Join-Path $Repository 'scripts\bundles\desktop.py'))){throw 'Repository must name the Hermes source checkout.'}
  $script:BuildCache=Assert-LocalWindowsPath $BuildCache
  $script:Output=Assert-LocalWindowsPath $Output
  $script:VersionState=Assert-LocalWindowsPath $VersionState
  $script:SetupExe=Assert-LocalWindowsPath $SetupExe
  $lock=Get-Content -LiteralPath (Join-Path $Repository 'pm\lock.json') -Raw | ConvertFrom-Json
  if(!$BuildPython){$script:BuildPython=Join-Path $BuildCache ('tools\python-'+$lock.packages.python.version+'-win32-x64\python.exe')}
  if(!$Node){$script:Node=Join-Path $BuildCache ('tools\node-'+$lock.packages.node.version+'-win32-x64\node.exe')}
  foreach($tool in @($BuildPython,$Node)) {
    $null=Assert-LocalWindowsPath $tool
    if(!(Test-Path -LiteralPath $tool -PathType Leaf)){throw 'Existing cached Windows Python/Node unavailable; specify -BuildPython/-Node. No installation attempted.'}
  }
  if($AcceptanceNodeModules){$script:AcceptanceNodeModules=Assert-LocalWindowsPath $AcceptanceNodeModules}
  if(!$CredentialsEnv -and (Test-Path -LiteralPath 'D:\repo\deliverables\.env' -PathType Leaf) -and !($LocalOnly -or $BuildOnly)){
    $script:CredentialsEnv='D:\repo\deliverables\.env'
  }
  if($CredentialsEnv){
    $login=Get-EcsSshUsername $CredentialsEnv
    if(!$login -and $CredentialsEnv -ieq 'D:\repo\deliverables\.env'){throw 'Missing ALI_ECS_SSH_USERNAME in deliverables .env'}
    if($login){
      if($login -cnotmatch '^[A-Za-z_][A-Za-z0-9_.-]*$'){throw 'Invalid ECS SSH username'}
      $resolvedTarget=$login+'@'+($SshTarget -split '@')[-1]
      if(($ResumeSigned -or $script:ExplicitSshTarget) -and $resolvedTarget -cne $SshTarget){throw 'ECS username differs from selected SSH target'}
      $script:SshTarget=$resolvedTarget
    }
  }
  if($CredentialsEnv){$script:CredentialsEnv=(Resolve-Path -LiteralPath $CredentialsEnv -ErrorAction Stop).ProviderPath}
  if($ChannelRecoveryMsix){$script:ChannelRecoveryMsix=Assert-LocalWindowsPath $ChannelRecoveryMsix}
  $git=Get-ValidatedNativeGit
  Set-ReleaseEnvironment 'PATH' ((Split-Path -Parent $git)+';'+$env:PATH)
  $trust=@($Repository.Replace('\','/'))
  $script:RuntimeRoot=$null
  $parent=Split-Path -Parent $Repository
  if((Split-Path -Leaf $Repository) -eq 'hermes-agent' -and (Test-Path -LiteralPath (Join-Path $parent '.gitmodules'))){$script:RuntimeRoot=$parent;$trust+=$parent.Replace('\','/')}
  $count=0
  if($env:GIT_CONFIG_COUNT -and (![int]::TryParse($env:GIT_CONFIG_COUNT,[ref]$count) -or $count -lt 0)){throw 'Invalid inherited GIT_CONFIG_COUNT.'}
  foreach($path in $trust){
    Set-ReleaseEnvironment "GIT_CONFIG_KEY_$count" 'safe.directory'
    Set-ReleaseEnvironment "GIT_CONFIG_VALUE_$count" $path
    $count++
  }
  Set-ReleaseEnvironment "GIT_CONFIG_KEY_$count" 'core.longpaths'
  Set-ReleaseEnvironment "GIT_CONFIG_VALUE_$count" 'true'
  Set-ReleaseEnvironment 'GIT_CONFIG_COUNT' ([string]($count+1))
  $head=& git.exe -C $Repository rev-parse HEAD
  if($LASTEXITCODE -ne 0){throw 'Native Windows Git cannot inspect the source repository.'}
  $script:SourceBinding=[ordered]@{repository=$Repository;toolingHermesHead=[string]$head;runtimeHead=$null;hermesGitlink=$null}
  if($RuntimeRoot){
    $runtimeGitArgs=@('-C',$RuntimeRoot)
    $runtimeHead=& git.exe @runtimeGitArgs rev-parse HEAD
    if($LASTEXITCODE -ne 0){throw 'Cannot inspect Runtime HEAD.'}
    $link=& git.exe @runtimeGitArgs ls-tree $runtimeHead -- hermes-agent
    if($LASTEXITCODE -ne 0 -or $link -notmatch '^160000 commit ([a-f0-9]{40})\s'){throw 'Cannot inspect recorded Hermes gitlink.'}
    $script:SourceBinding.runtimeHead=[string]$runtimeHead;$script:SourceBinding.hermesGitlink=$Matches[1]
    if($ExpectedRuntimeCommit -and $runtimeHead -cne $ExpectedRuntimeCommit){
      throw 'Windows Runtime HEAD differs from the approved release commit.'
    }
    # Bind the committed Workspace expectation before any failure can be recorded.
    # Initialize-PinnedWorkspaceRenderer independently qualifies actual checkout bytes.
    if($Commit){
      $workspaceLink=& git.exe @runtimeGitArgs ls-tree $runtimeHead -- hermes-workspace
      if($LASTEXITCODE -ne 0 -or $workspaceLink -cnotmatch '^160000 commit ([a-f0-9]{40})\s+hermes-workspace$'){
        throw 'Runtime release has no pinned Workspace renderer source.'
      }
      $script:SourceBinding['workspaceGitlink']=$Matches[1]
    }
    Assert-ApplicationToolingBinding
  }
  if($ExpectedRuntimeCommit -and (!$RuntimeRoot -or !$Commit)){throw 'ExpectedRuntimeCommit requires a Runtime checkout and an exact Hermes Commit.'}
  if($ToolingQualification -and !$RuntimeRoot){throw 'Tooling qualification requires Runtime source ownership.'}
  if($Commit -and !$RuntimeRoot){throw 'Commit builds require the Runtime checkout and its pinned Hermes gitlink.'}
}
function Get-AuthenticatedToolingContinuation {
  return Get-Variable qualifiedContinuation -Scope Script -ValueOnly -ErrorAction SilentlyContinue
}
function Read-ToolingQualification([string]$Path,[string]$Signer) {
  Assert-NoReparseAncestor $Path
  Assert-NoReparseAncestor ($Path+'.p7s')
  $bytes=[IO.File]::ReadAllBytes($Path)
  $signature=[IO.File]::ReadAllBytes(($Path+'.p7s'))
  $cms=[Security.Cryptography.Pkcs.SignedCms]::new([Security.Cryptography.Pkcs.ContentInfo]::new($bytes),$true)
  $cms.Decode($signature)
  $cms.CheckSignature($true)
  if($cms.SignerInfos.Count -ne 1 -or $cms.SignerInfos[0].Certificate.Thumbprint -cne $Signer){throw 'Tooling qualification signer is not the release authority.'}
  $q=[Text.Encoding]::UTF8.GetString($bytes) | ConvertFrom-Json
  if($q.contract -cne 'semantier-tooling-transition-v1'){throw 'Unknown tooling transition contract.'}
  $script:qualificationBytes=$bytes;$script:qualificationSignature=$signature
  return $q
}
function Assert-ApplicationToolingBinding {
  $continuationPath=Get-Variable ToolingContinuation -ValueOnly -ErrorAction SilentlyContinue
  if($continuationPath -and !$ToolingQualification){throw 'Continuation requires the unchanged original qualification.'}
  if(!$ToolingQualification){
    if($Commit -and ($Commit -cne $script:SourceBinding.hermesGitlink -or $script:SourceBinding.toolingHermesHead -cne $Commit)){
      throw 'Requested commit and actual Hermes HEAD must equal the Runtime gitlink; synchronize the pinned source first.'
    }
    return
  }
  # The existing release signer qualifies exact bytes, not an arbitrary caller's certificate.
  if(!$script:explicitOutput -or !$Commit -or $NewRun -or $Latest -or $BuildMode -cne 'Prod' -or !$LocalOnly -or
    $DesktopOnly -or $SetupOnly -or $LocalSetup -or $UpdateSetup -or $PreflightOnly -or $ResumeSigned -or $NativeUpdateFrom){
    throw 'Tooling transition requires explicit retained Output, Commit, Prod and LocalOnly.'
  }
  $q=Read-ToolingQualification $ToolingQualification '57BF15739B4AA447842EAF388856A01B4E5029FF'
  Assert-ToolingQualificationIdentity $q
  $script:qualifiedTooling=$q
  if($continuationPath){
    $c=Read-ToolingContinuation $continuationPath '57BF15739B4AA447842EAF388856A01B4E5029FF'
    Assert-ToolingContinuationIdentity $c
    $active=$q | ConvertTo-Json -Depth 8 | ConvertFrom-Json
    foreach($name in @('toolingCommit','operatorSha256','recoveryCommit','recoveryOperatorSha256')){$active.$name=$c.$name}
    Assert-QualifiedToolingSource $active $PSCommandPath
    $script:qualifiedContinuation=$c
    # The original native archive contract requires LF throughout descendants.
    $count=[int]$env:GIT_CONFIG_COUNT
    Set-ReleaseEnvironment "GIT_CONFIG_KEY_$count" 'core.autocrlf'
    Set-ReleaseEnvironment "GIT_CONFIG_VALUE_$count" 'false'
    Set-ReleaseEnvironment 'GIT_CONFIG_COUNT' ([string]($count+1))
  } else {Assert-QualifiedToolingSource $q $PSCommandPath}
}
function Assert-QualifiedToolingSource($Q,[string]$OperatorPath) {
  if($q.toolingCommit -cne $script:SourceBinding.toolingHermesHead -or $q.toolingCommit -cne $script:SourceBinding.hermesGitlink -or
     $q.operatorSha256 -cne (Hash $OperatorPath) -or [IO.Path]::GetFullPath($OperatorPath) -ine (Join-Path $Repository 'scripts/deploy-ecs.ps1')){
    throw 'Qualified tooling does not match the committed Runtime gitlink and executing operator.'
  }
  foreach($path in @('scripts/deploy-ecs.ps1','scripts/bundles/desktop.py','apps/desktop/scripts/run-electron-builder.mjs','pm/lock.json','scripts/deploy-ecs-continuation.ps1')){
    $blob=Get-SourceGit $Repository @('rev-parse',('HEAD:'+$path))
    if((Get-SourceGit $Repository @('hash-object','--path',$path,(Join-Path $Repository $path))) -cne $blob){throw 'Uncommitted tooling input.'}
  }
  $link=Get-SourceGit $RuntimeRoot @('ls-tree',$q.applicationRuntime,'hermes-agent')
  if($link -cnotmatch ('^160000 commit '+$Commit+'\s')){throw 'Frozen application Runtime/gitlink mismatch.'}
  # The previously qualified residue implementation must remain byte-for-byte equivalent.
  $baseline=(Get-SourceGit $Repository @('show',($q.recoveryCommit+':scripts/deploy-ecs.ps1'))).Replace("`r`n","`n")
  $errors=$null
  $old=[Management.Automation.Language.Parser]::ParseInput($baseline,[ref]$null,[ref]$errors)
  if($errors){throw 'Qualified recovery source unavailable.'}
  $current=[Management.Automation.Language.Parser]::ParseFile($OperatorPath,[ref]$null,[ref]$errors)
  if($errors){throw 'Current tooling parse failed.'}
  foreach($name in @('Restore-OwnedSourceResidue','Get-PinnedResidueJunction','Get-ResidueInventory','Assert-ResidueBindings','Initialize-LocalBuildSource','Assert-RegisteredSource','Assert-SourceOwner','Assert-StageInactive')){
    $a=$old.Find({param($n)$n -is [Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -ceq $name},$true)
    $b=$current.Find({param($n)$n -is [Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -ceq $name},$true)
    if(!$a -or !$b -or $a.Extent.Text.Replace("`r`n","`n") -cne $b.Extent.Text.Replace("`r`n","`n")){throw ('Qualified recovery contract changed: '+$name)}
  }
}
function Assert-ToolingQualificationIdentity($Q) {
  if($Q.contract -cne 'semantier-tooling-transition-v1' -or
     $Q.applicationCommit -cne '4891d1b294a8c1d78aa98fc746bbd91d4de2ec6b' -or
     $Q.applicationRuntime -cne 'ea33018bb024f1e445cd592153bfe68a4f90ae2a' -or
     $Q.originalOperatorSha256 -cne '409eebcb740bd127cd997dc271d920834f70ebc060f1046d002b0f1c9fa50976' -or
     $Q.recoveryCommit -cne '07172caece63d2a8fb6e3f6cefcb5b0527e485c7' -or
     $Q.recoveryOperatorSha256 -cne 'f1fb1a9cf298ecfc7e789af169f40ecd6c8fd2b37974471d70ceae95a18cd506' -or
     $Q.version -cne '0.0.129' -or $Q.buildId -cne '8b19a2c012444a959b2370160324402a' -or
     $Q.run -cne $Output -or $Q.applicationCommit -cne $Commit -or $Q.buildId -cne $BuildId -or
     $Q.toolingCommit -cnotmatch '^[a-f0-9]{40}$' -or $Q.operatorSha256 -cnotmatch '^[a-f0-9]{64}$'){
    throw 'Tooling qualification is outside the authorized frozen v129 scope.'
  }
}
function Confirm-ToolingTransition($Record,[string]$Inputs,[switch]$RequireExisting) {
  if(!$ToolingQualification){
    if($Record.inputs -cne $Inputs){throw 'Saved source/toolchain configuration changed; preserve the reservation and use a fresh run.'}
    return
  }
  $q=$script:qualifiedTooling
  if(!$q){throw 'Tooling qualification has not been authenticated.'}
  Assert-ToolingQualificationIdentity $q
  $authenticated=[Text.Encoding]::UTF8.GetString($script:qualificationBytes) | ConvertFrom-Json
  if(($authenticated | ConvertTo-Json -Depth 8 -Compress) -cne ($q | ConvertTo-Json -Depth 8 -Compress)){throw 'Authenticated qualification changed.'}
  if($q.originalInputs -cne $Record.inputs){throw 'Original inputs differ from signed qualification.'}
  $old=$Record.inputs | ConvertFrom-Json
  $new=$Inputs | ConvertFrom-Json
  if($old.operator -cne $q.originalOperatorSha256 -or $new.operator -cne $q.operatorSha256){throw 'Incorrect old/new tooling hash.'}
  if(($old.PSObject.Properties.Name -join ',') -cne 'python,node,driver,runner,operator,lock' -or
     ($new.PSObject.Properties.Name -join ',') -cne 'python,node,driver,runner,operator,lock'){throw 'Unknown tooling inputs schema.'}
  foreach($name in @('python','node','driver','runner','lock')){
    if($old.$name -cnotmatch '^[a-f0-9]{64}$' -or $old.$name -cne $new.$name){throw ('Incompatible frozen input: '+$name)}
  }
  $leases=[Collections.Generic.List[IDisposable]]::new()
  try {
    foreach($path in @((Get-DeploymentPath $Output '.source.lock'),(Join-Path $BuildCache '.desktop-build.lock'))){
      Assert-NoReparseAncestor $path
      $lease=[IO.File]::Open($path,'OpenOrCreate','ReadWrite','None');$leases.Add($lease)
      $lease.Lock(0,1)
    }
    # Re-read after locking; a prior reader cannot authorize a concurrent writer's new state.
    $locked=Read-CommitBuild $script:statusLog
    if(($locked | ConvertTo-Json -Depth 32 -Compress) -cne ($Record | ConvertTo-Json -Depth 32 -Compress)){throw 'Build changed before transition lock.'}
    $owner=Read-SourceOwner
    Assert-SourceOwner $owner $BuildSource $Commit
    Assert-StageInactive $owner
    Assert-NoReparseAncestor $VersionState
    Assert-NoReparseAncestor $script:statusLog
    if($IsWindows -and (Get-Acl -LiteralPath $Output).GetOwner([Security.Principal.SecurityIdentifier]).Value -cne
      [Security.Principal.WindowsIdentity]::GetCurrent().User.Value){throw 'Foreign run ownership.'}
    $ledger=Get-Content -LiteralPath $VersionState -Raw | ConvertFrom-Json
    $request=Get-Content -LiteralPath $Record.request -Raw | ConvertFrom-Json
    if($ledger.kind -cne 'semantier-windows-build-version-v1' -or $ledger.sourceCommit -cne $Commit -or $ledger.version -cne $q.version -or
       $Record.commit -cne $Commit -or $Record.version -cne $q.version -or $Record.source -cne $BuildSource -or $Record.cache -cne $BuildCache -or
       $request.commit -cne $Commit -or $request.version -cne $q.version -or $request.buildId -cne $q.buildId -or
       $request.sequence -ne 129 -or $request.publicBase -cne $Record.publicBase){throw 'Frozen reservation/build request mismatch.'}
    $evidence=[ordered]@{contract=$q.contract;run=$Output;applicationCommit=$Commit;applicationRuntime=$q.applicationRuntime;
      version=$q.version;buildId=$q.buildId;originalInputs=$Record.inputs;originalOperatorSha256=$old.operator;
      toolingCommit=$q.toolingCommit;operatorSha256=$new.operator;recoveryCommit=$q.recoveryCommit;recoveryOperatorSha256=$q.recoveryOperatorSha256;
      reservationSha256=(Hash $VersionState);requestSha256=(Hash $Record.request);
      qualification=[Convert]::ToBase64String($script:qualificationBytes);
      signature=[Convert]::ToBase64String($script:qualificationSignature)}
    $binding=$evidence | ConvertTo-Json -Depth 8 -Compress
    $bytes=[IO.File]::ReadAllBytes($script:statusLog)
    if($q.reservationSha256 -cne $evidence.reservationSha256 -or $q.requestSha256 -cne $evidence.requestSha256 -or
       $q.checkpointPrefixLength -le 0 -or $q.checkpointPrefixLength -gt $bytes.Length){throw 'Signed frozen run evidence changed.'}
    $qualifiedPrefix=[byte[]]::new($q.checkpointPrefixLength);[Array]::Copy($bytes,$qualifiedPrefix,$qualifiedPrefix.Length)
    if([Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($qualifiedPrefix)).ToLowerInvariant() -cne $q.checkpointPrefixSha256){throw 'Signed checkpoint prefix changed.'}
    $found=$false
    foreach($line in [Text.Encoding]::UTF8.GetString($bytes) -split "`n"){
      if(!$line.Trim()){continue}
      try{$event=$line | ConvertFrom-Json -ErrorAction Stop}catch{continue} # Incomplete append is inert; retain its bytes.
      if($event.type -cne 'tooling-transition'){continue}
      if($found -or $event.contract -cne $q.contract -or $event.sequence -ne 1 -or $event.binding -cne $binding -or
         $event.prefixLength -lt 0 -or $event.prefixLength -ge $bytes.Length){throw 'Conflicting tooling transition.'}
      $prefix=[byte[]]::new($event.prefixLength);[Array]::Copy($bytes,$prefix,$prefix.Length)
      if([Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($prefix)).ToLowerInvariant() -cne $event.prefixSha256){throw 'Historical checkpoint prefix changed.'}
      $found=$true
    }
    if(!$found -and $RequireExisting){throw 'Original tooling transition missing; continuation cannot reconstruct history.'}
    if(!$found){ # Revalidation never duplicates a completed transition.
      if($Record.stage -cne 'reserved'){throw 'Initial tooling transition requires the retained interrupted reservation.'}
      Write-RunEvent @{type='tooling-transition';contract=$q.contract;sequence=1;at=[DateTime]::UtcNow.ToString('o');binding=$binding;
        prefixLength=$bytes.Length;prefixSha256=[Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($bytes)).ToLowerInvariant()}
    }
    $durable=[IO.File]::Open($script:statusLog,'Open','Write','Read')
    try{$durable.Flush($true)}finally{$durable.Dispose()}
  } finally {foreach($lease in $leases){$lease.Dispose()}}
}
function Preserve-ToolingPreparationFailure($Previous) {
  foreach($name in @('result','commit','signing','installation','publication')){
    if(!$Previous.PSObject.Properties[$name]){return $false}
  }
  $application=if($Commit){$Commit}else{$SourceCommit}
  if($Previous.result -cnotin @('FAIL','STOP') -or $Previous.commit -cne $application -or
     $Previous.signing -cne 'NOT_RUN' -or $Previous.installation -cne 'NOT_RUN' -or $Previous.publication -cne 'NOT_RUN'){
    return $false
  }
  foreach($name in @('sha256','signedMsix','unsignedSha256','plan')){
    if($Previous.PSObject.Properties[$name] -and $Previous.$name){return $false}
  }
  $eventType='tooling-preparation-failure';$contract='semantier-tooling-transition-v1'
  if(!$ToolingQualification -or !$script:qualifiedTooling){
    # Input verification has already pinned the complete unsigned package. A
    # retained preparation STOP is not an older signed release receipt.
    if($Commit -or !$NativeUpdateFrom -or !$NativePublishOnly -or !$SkipLocalInstall -or !$OssSetupQualification){return $false}
    $build=Read-CommitBuild $script:statusLog
    if($Msix -ine (Get-DeploymentPath $Output 'unsigned.msix') -or !$build -or $build.stage -cne 'built' -or $build.commit -cne $SourceCommit -or
      ($build.version+'.0') -cne $Version -or $build.msix -ine $Msix -or
      $build.request -ine (Get-DeploymentPath $Output 'channel-request.json') -or
      $build.sha256 -cne $ExpectedInputSha256 -or (Hash $Msix) -cne $ExpectedInputSha256){return $false}
    $request=Get-Content -LiteralPath $build.request -Raw | ConvertFrom-Json
    if($request.buildId -cne $BuildId -or $request.commit -cne $SourceCommit -or $request.version -cne $build.version){return $false}
    $eventType='build-preparation-failure';$contract='semantier-built-package-resume-v1'
  }
  $binding=$Previous | ConvertTo-Json -Depth 32 -Compress
  foreach($line in [IO.File]::ReadAllLines($script:statusLog)){
    try{$event=$line | ConvertFrom-Json -ErrorAction Stop}catch{continue}
    if(!$event -or !$event.PSObject.Properties['type'] -or $event.type -cne $eventType){continue}
    if($event.contract -cne $contract -or $event.previous -cne $binding){throw 'Conflicting historical preparation failure.'}
    return $true
  }
  Write-RunEvent @{type=$eventType;contract=$contract;
    at=[DateTime]::UtcNow.ToString('o');previous=$binding}
  return $true
}
# Ordinary local Prod continuation is distinct from the authenticated cloud/tooling transition.
function Test-LocalCommitRecoveryMode {
  return ($LocalOnly -and $BuildMode -ceq 'Prod' -and $Commit -cmatch '^[a-f0-9]{40}$' -and
    !$ExpressLocalUpdate -and !$BuildOnly -and !$NativeUpdateFrom -and !$NativePublishOnly -and
    !$SkipLocalInstall -and !$OssSetupQualification -and !$ResumeSigned -and !$ForwardOnly -and
    !$FirstChannel1Head -and !$ToolingQualification -and !$ToolingContinuation)
}
function Read-LocalCommitReservation($Record) {
  if(!$Record){throw 'Local recovery reservation missing.'}
  foreach($name in @('stage','commit','version','source','publicBase','cache','request','prepared','msix')){
    if(!$Record.PSObject.Properties[$name]){throw "Local recovery reservation missing $name."}
  }
  if($Record.stage -cnotin @('reserved','built') -or $Record.commit -cne $Commit -or
    $Record.version -cnotmatch '^0\.0\.[1-9][0-9]*$' -or [Version]$Record.version -gt [Version]'0.0.65535' -or
    $Record.source -ine $BuildSource -or
    ($Record.source -ine (Get-DeploymentPath $Output 'source') -and $Record.source -ine (Get-RetainedSourcePath $Output)) -or
    $Record.publicBase -cne $PublicBase -or $Record.cache -ine $BuildCache){
    throw 'Local recovery reservation identity mismatch.'
  }
  foreach($item in @{request='channel-request.json';prepared='desktop-job\prepared.json';msix='unsigned.msix'}.GetEnumerator()){
    if([IO.Path]::GetFullPath($Record.($item.Key)) -ine (Get-DeploymentPath $Output $item.Value)){
      throw 'Local recovery reservation path escaped the selected run.'
    }
    Assert-NoReparseAncestor $Record.($item.Key)
  }
  Assert-NoReparseAncestor $VersionState
  if(!(Test-Path -LiteralPath $VersionState -PathType Leaf)){throw 'Local recovery reservation ledger missing.'}
  $ledger=Get-Content -LiteralPath $VersionState -Raw | ConvertFrom-Json -ErrorAction Stop
  foreach($name in @('kind','version','sourceCommit')){
    if(!$ledger.PSObject.Properties[$name]){throw 'Local recovery reservation ledger is incomplete.'}
  }
  if($ledger.kind -cne 'semantier-windows-build-version-v1' -or $ledger.sourceCommit -cne $Commit -or
    $ledger.version -cne $Record.version -or ($ExpectedVersion -and $ExpectedVersion -cne ($Record.version+'.0'))){
    throw 'Local recovery reservation ledger identity mismatch.'
  }
  if(!(Test-Path -LiteralPath $Record.request -PathType Leaf)){throw 'Local recovery request missing.'}
  $request=Get-Content -LiteralPath $Record.request -Raw | ConvertFrom-Json -ErrorAction Stop
  foreach($name in @('schema','channel','repository','semantierScope','commit','controllerCommit','version',
    'windowsVersion','publicBase','sequence','buildId')){
    if(!$request.PSObject.Properties[$name]){throw "Local recovery request missing $name."}
  }
  if($request.schema -isnot [long] -and $request.schema -isnot [int]){throw 'Local recovery request schema must be numeric.'}
  if($request.sequence -isnot [long] -and $request.sequence -isnot [int]){throw 'Local recovery request sequence must be numeric.'}
  if($request.schema -ne 1 -or $request.channel -cne 'semantier-acceptance' -or
    $request.repository -cne 'chris-han/hermes-agent' -or $request.semantierScope -cne 'semantier-windows-x64/v1' -or
    $request.commit -cne $Commit -or $request.controllerCommit -cne $Commit -or
    $request.version -cne $Record.version -or $request.windowsVersion -cne ($Record.version+'.0') -or
    $request.publicBase -cne $PublicBase -or $request.sequence -ne ([Version]$Record.version).Build -or
    $request.buildId -cne $request.windowsVersion){
    throw 'Local recovery request identity mismatch.'
  }
  return $request
}
function Resolve-LocalReservedBuildId($Record,[string]$SelectedBuildId,[bool]$Explicit) {
  $request=Read-LocalCommitReservation $Record
  if($Explicit -and $SelectedBuildId -cne $request.buildId){throw 'Explicit BuildId differs from the retained local request.'}
  return [string]$request.buildId
}
function Get-LocalCheckpointPrefixHash([string]$Path,[long]$Length) {
  $stream=[IO.File]::Open($Path,'Open','Read','ReadWrite')
  $hash=[Security.Cryptography.IncrementalHash]::CreateHash([Security.Cryptography.HashAlgorithmName]::SHA256)
  try {
    if($Length -lt 0 -or $Length -gt $stream.Length){throw 'Local preparation history checkpoint prefix truncated.'}
    $buffer=[byte[]]::new(65536);$remaining=$Length
    while($remaining -gt 0){
      $read=$stream.Read($buffer,0,[int][Math]::Min($remaining,$buffer.Length))
      if(!$read){throw 'Local preparation history checkpoint prefix truncated.'}
      $hash.AppendData($buffer,0,$read);$remaining-=$read
    }
    return [Convert]::ToHexString($hash.GetHashAndReset()).ToLowerInvariant()
  } finally {$hash.Dispose();$stream.Dispose()}
}
function Assert-LocalPreparationSourceBinding($Previous) {
  if(!$Previous.PSObject.Properties['binding'] -or !$Previous.binding -or !$script:SourceBinding){
    throw 'Local preparation failure lacks the original source binding.'
  }
  $fields=@('repository','toolingHermesHead','runtimeHead','hermesGitlink','workspaceGitlink')
  foreach($name in $fields){
    if(!$Previous.binding.PSObject.Properties[$name] -or !$script:SourceBinding.Contains($name)){
      throw "Local preparation failure source binding missing $name."
    }
    $value=[string]$script:SourceBinding[$name]
    if($name -eq 'repository'){
      if(!$value -or $Previous.binding.$name -ine $value){throw 'Local preparation failure repository binding differs.'}
    } elseif($value -cnotmatch '^[a-f0-9]{40}$' -or $Previous.binding.$name -cne $value){
      throw "Local preparation failure source binding differs: $name."
    }
  }
  if($script:SourceBinding.hermesGitlink -cne $Commit -or $script:SourceBinding.toolingHermesHead -cne $Commit){
    throw 'Local preparation failure does not bind the exact Agent commit.'
  }
}
function Assert-LocalPreparationReceipt($Previous) {
  # An apparent preparation receipt must never fall through to legacy signed import on mismatch.
  foreach($name in @('commit','signing','installation','publication','error','result')){
    if(!$Previous.PSObject.Properties[$name]){throw "Local preparation failure receipt missing $name."}
  }
  if($Previous.commit -cne $Commit -or $Previous.result -cnotin @('FAIL','STOP') -or !$Previous.error -or
    $Previous.signing -cne 'NOT_RUN' -or $Previous.installation -cne 'NOT_RUN' -or $Previous.publication -cne 'NOT_RUN'){
    throw 'Local preparation failure is not an exact pre-signing failure.'
  }
  foreach($name in @('sha256','signedMsix','unsignedSha256','unsignedMsix','plan')){
    if($Previous.PSObject.Properties[$name]){throw 'Local preparation failure contains ambiguous release artifact fields.'}
  }
  Assert-LocalPreparationSourceBinding $Previous
}
function Assert-LocalPreparationHistory([switch]$Archive) {
  if(!(Test-LocalCommitRecoveryMode)){return}
  $path=Get-DeploymentPath $Output 'result.json'
  Assert-NoReparseAncestor $path
  Assert-NoReparseAncestor $script:statusLog
  $seen=@{}
  if(Test-Path -LiteralPath $script:statusLog -PathType Leaf){
    $reader=[IO.StreamReader]::new($script:statusLog)
    try {
      while($null -ne ($line=$reader.ReadLine())){
        if($line -notmatch '"type"\s*:\s*"local-previous-receipt"'){continue}
        try {
          $event=$line|ConvertFrom-Json -ErrorAction Stop
          $bytes=[Convert]::FromBase64String($event.receiptBase64)
          $digest=[Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($bytes)).ToLowerInvariant()
          if($event.type -cne 'local-previous-receipt' -or $event.receiptSha256 -cne $digest -or
             $event.receiptBase64 -cne [Convert]::ToBase64String($bytes) -or $seen.ContainsKey($digest)){throw 'Invalid archive entry'}
          $previous=[Text.UTF8Encoding]::new($false,$true).GetString($bytes) | ConvertFrom-Json -ErrorAction Stop
        } catch {throw 'Local preparation history contains a corrupt or duplicate receipt.'}
        Assert-LocalPreparationReceipt $previous
        $seen[$digest]=$true
      }
    } finally {$reader.Dispose()}
  }
  if(!(Test-Path -LiteralPath $path -PathType Leaf)){
    if($seen.Count){throw 'Local preparation history is missing the latest receipt.'}
    return
  }
  $raw=[IO.File]::ReadAllBytes($path)
  $prior=[Text.UTF8Encoding]::new($false,$true).GetString($raw) | ConvertFrom-Json -ErrorAction Stop
  # Existing signed/installation receipts have their own continuation and proof.
  if(!$prior.PSObject.Properties['result']){throw 'Local preparation history receipt has no result.'}
  if($prior.result -cnotin @('FAIL','STOP') -or $prior.PSObject.Properties['plan']){return}
  Assert-LocalPreparationReceipt $prior
  if(!$Archive){return}
  if(!$script:sourceLease){throw 'Local preparation archive requires the source lease.'}
  $hash=[Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($raw)).ToLowerInvariant()
  if((Hash $path) -cne $hash){throw 'Local preparation history changed during archival.'}
  if(!$seen.ContainsKey($hash)){
    Write-RunEvent @{type='local-previous-receipt';at=[DateTime]::UtcNow.ToString('o');
      receiptSha256=$hash;receiptBase64=[Convert]::ToBase64String($raw)}
  }
}
function Preserve-LocalBuildPreparationFailure($Previous,$Built) {
  if(!(Test-LocalCommitRecoveryMode) -or !$Previous -or !$Previous.PSObject.Properties['result'] -or
    $Previous.result -cnotin @('FAIL','STOP') -or
    !($Previous.PSObject.Properties['commit'] -or $Previous.PSObject.Properties['signing'] -or
      $Previous.PSObject.Properties['installation'])){return $false}
  if($Commit -cne $SourceCommit){throw 'Local preparation failure source differs.'}
  Assert-LocalPreparationReceipt $Previous
  Assert-LocalPreparationHistory
  if(!$script:sourceLease){throw 'Local preparation failure recovery requires the existing exclusive source lease.'}
  foreach($path in @((Get-DeploymentPath $Output 'SemantierAgent.msix'),(Get-DeploymentPath $Output 'SemantierAgent.msix.sha256'))){
    Assert-NoReparseAncestor $path
    if(Test-Path -LiteralPath $path){throw 'Local preparation failure has ambiguous signed artifact bytes.'}
  }
  Assert-NoReparseAncestor $script:statusLog
  $build=Read-CommitBuild $script:statusLog
  if(!$build -or !$Built -or $build.stage -cne 'built' -or !$build.PSObject.Properties['sha256'] -or
    $build.sha256 -cnotmatch '^[a-f0-9]{64}$' -or $build.sha256 -cne $ExpectedInputSha256 -or
    $build.msix -ine $Msix -or !(Test-Path -LiteralPath $Msix -PathType Leaf) -or (Hash $Msix) -cne $ExpectedInputSha256){
    throw 'Local preparation recovery unsigned MSIX does not match the rebuilt checkpoint.'
  }
  foreach($name in @('stage','commit','version','source','publicBase','cache','request','prepared','msix','sha256','inputs')){
    if(!$build.PSObject.Properties[$name] -or !$Built.PSObject.Properties[$name] -or $build.$name -cne $Built.$name){
      throw 'Local preparation recovery unsigned build checkpoint differs from the selected build.'
    }
  }
  $request=Read-LocalCommitReservation $build
  if($request.buildId -cne $BuildId -or $request.windowsVersion -cne $Version){
    throw 'Local preparation recovery unsigned build version or BuildId differs.'
  }
  $resultPath=Get-DeploymentPath $Output 'result.json'
  Assert-NoReparseAncestor $resultPath
  $raw=[IO.File]::ReadAllBytes($resultPath)
  $receiptHash=[Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($raw)).ToLowerInvariant()
  $readback=Get-Content -LiteralPath $resultPath -Raw | ConvertFrom-Json -ErrorAction Stop
  if(($readback | ConvertTo-Json -Compress -Depth 32) -cne ($Previous | ConvertTo-Json -Compress -Depth 32) -or
    (Hash $resultPath) -cne $receiptHash){throw 'Local preparation history failure receipt changed.'}
  $binding=([ordered]@{source=$SourceCommit;version=$Version;buildId=$BuildId;unsignedSha256=$ExpectedInputSha256;
    requestSha256=(Hash $build.request);reservationSha256=(Hash $VersionState);sourceBinding=$script:SourceBinding} |
    ConvertTo-Json -Compress -Depth 16)
  $contract='semantier-local-built-package-resume-v1';$history=$null
  $reader=[IO.StreamReader]::new($script:statusLog)
  try {
    while($null -ne ($line=$reader.ReadLine())){
      if($line -notmatch '"type"\s*:\s*"(?:checkpoint|build|local-build-preparation-failure)"'){continue}
      try{$event=$line|ConvertFrom-Json -ErrorAction Stop}catch{throw 'Local preparation history contains an incomplete release record.'}
      if($event.type -ceq 'checkpoint'){throw 'Local preparation failure conflicts with an existing release checkpoint.'}
      if($event.type -cne 'local-build-preparation-failure'){continue}
      if($history){throw 'Conflicting local preparation history records.'}
      $history=$event
    }
  } finally {$reader.Dispose()}
  if($history){
    foreach($name in @('contract','binding','receiptSha256','receiptBase64','checkpointPrefixLength','checkpointPrefixSha256')){
      if(!$history.PSObject.Properties[$name]){throw 'Local preparation history record is incomplete.'}
    }
    if($history.contract -cne $contract -or $history.binding -cne $binding -or $history.receiptSha256 -cne $receiptHash -or
      $history.receiptBase64 -cne [Convert]::ToBase64String($raw) -or
      (Get-LocalCheckpointPrefixHash $script:statusLog $history.checkpointPrefixLength) -cne $history.checkpointPrefixSha256){
      throw 'Conflicting local preparation history; preserve and inspect.'
    }
    return $true
  }
  $prefixLength=(Get-Item -LiteralPath $script:statusLog).Length
  $prefixHash=Get-LocalCheckpointPrefixHash $script:statusLog $prefixLength
  Write-RunEvent @{type='local-build-preparation-failure';contract=$contract;at=[DateTime]::UtcNow.ToString('o');
    binding=$binding;receiptSha256=$receiptHash;receiptBase64=[Convert]::ToBase64String($raw);
    checkpointPrefixLength=$prefixLength;checkpointPrefixSha256=$prefixHash}
  $durable=[IO.File]::Open($script:statusLog,'Open','Write','Read')
  try{$durable.Flush($true)}finally{$durable.Dispose()}
  return $true
}

function Initialize-ReactCompilerCache([string]$Source) {
  # The admitted Vite config already keys compiled output by module text,
  # relative module path, lockfile, compiler helper, config and NODE_ENV.
  # Keep that cache outside disposable source without patching pinned code.
  $sourceRoot=Assert-LocalWindowsPath $Source
  $shared=Assert-LocalWindowsPath (Join-Path $BuildCache 'react-compiler\desktop')
  $local=Join-Path $sourceRoot 'apps\desktop\node_modules\.cache\hermes-react-compiler'
  if(!(Test-Path -LiteralPath (Join-Path $sourceRoot 'apps\desktop\scripts\compiler-cache.mjs'))){
    Report-Status 'React Compiler cache: selected source has no cache helper; unchanged.'
    return
  }
  New-Item -ItemType Directory -Path $shared -Force | Out-Null
  New-Item -ItemType Directory -Path (Split-Path -Parent $local) -Force | Out-Null
  # Resolve dependency junctions before writing: never mutate Linux dependencies.
  $realParent=& $Node -e 'const fs=require("node:fs");process.stdout.write(fs.realpathSync(process.argv[1]))' (Split-Path -Parent $local)
  if($LASTEXITCODE -ne 0){throw 'Cannot resolve React Compiler cache parent.'}
  $null=Assert-LocalWindowsPath ([string]$realParent)
  if(Test-Path -LiteralPath $local){
    $item=Get-Item -LiteralPath $local -Force
    if($item.Attributes -band [IO.FileAttributes]::ReparsePoint){
      $realCache=& $Node -e 'const fs=require("node:fs");process.stdout.write(fs.realpathSync(process.argv[1]))' $local
      if($LASTEXITCODE -ne 0 -or [IO.Path]::GetFullPath([string]$realCache).TrimEnd('\') -ine $shared.TrimEnd('\')){
        throw 'React Compiler cache points elsewhere; preserve and inspect existing link.'
      }
      Report-Status ('Reusing persistent React Compiler cache: '+$shared)
      return
    }
    if(!$item.PSIsContainer){throw 'React Compiler cache path is not a directory.'}
    # Seed warm entries once; retain the original rather than deleting work.
    & "$env:WINDIR\System32\robocopy.exe" $local $shared /E /XJ /R:1 /W:1 /NFL /NDL /NP | Out-Null
    if($LASTEXITCODE -gt 7){throw 'React Compiler cache seed failed.'}
    Move-Item -LiteralPath $local -Destination ($local+'.previous-'+[Guid]::NewGuid().ToString('N'))
  }
  New-Item -ItemType Junction -Path $local -Target $shared | Out-Null
  Report-Status ('Persistent React Compiler cache ready: '+$shared)
}
function Assert-NoReparseAncestor([string]$Path) {
  $cursor=[IO.Path]::GetFullPath($Path)
  while($cursor){
    if(Test-Path -LiteralPath $cursor){
      if((Get-Item -LiteralPath $cursor -Force).Attributes -band [IO.FileAttributes]::ReparsePoint){throw "Reparse point in build path: $cursor"}
    }
    $cursor=[IO.Path]::GetDirectoryName($cursor)
  }
}
function Get-RetainedSourcePath([string]$Run) {
  return (Join-Path ([IO.Path]::GetDirectoryName($Run)) 'desktop-native-x64\source')
}
function Save-RetainedOwner($Owner,[string]$State,[string]$From) {
  if(!$script:retainedLease){throw 'Cross-version source lease missing.'}
  $journal=Join-Path (Split-Path -Parent $Owner.source) 'owner.json'
  foreach($item in @($journal,($journal+'.tmp'),($journal+'.previous'))){
    Assert-NoReparseAncestor $item
    if((Test-Path -LiteralPath $item) -and (Get-Item -LiteralPath $item -Force).LinkType){throw 'Linked source ownership record.'}
  }
  Save-Json ([ordered]@{state=$State;owner=$Owner;from=$From;at=[DateTime]::UtcNow.ToString('o')}) $journal
}
function Open-RetainedSource($Owner) {
  # Keep absolute editable paths stable. Every invocation also holds the per-run
  # lease through packaging, signing and acceptance. No object/database copies.
  $source=$Owner.source
  if($source -ine (Get-RetainedSourcePath $Output) -or !$script:sourceLease){throw 'Expected the local retained source and run lease.'}
  $root=Split-Path -Parent $source
  Assert-NoReparseAncestor $root
  $null=[IO.Directory]::CreateDirectory($root)
  $lock=Join-Path $root '.source.lock'
  $journal=Join-Path $root 'owner.json'
  Assert-NoReparseAncestor $lock
  $script:retainedLease=[IO.File]::Open($lock,'OpenOrCreate','ReadWrite','None')
  Assert-NoReparseAncestor $journal
  $from=''
  if(Test-Path -LiteralPath $journal -PathType Leaf){
    $record=Get-Content -LiteralPath $journal -Raw | ConvertFrom-Json -ErrorAction Stop
    $last=$record.owner
    if($record.state -cnotin @('active','idle') -or !$last -or
       !(Test-DeploymentDirectoryName $last.run) -or
       [IO.Path]::GetDirectoryName($last.run) -ine [IO.Path]::GetDirectoryName($Output) -or
       $last.commit -cnotmatch '^[a-f0-9]{40}$' -or
       ($record.state -ceq 'active' -and ($last.run -ine $Output -or $last.commit -cne $Owner.commit))){
      throw 'Unproven cross-run ownership or interrupted prior run. Resume its exact run before transfer.'
    }
    Assert-SourceOwner $last $source $last.commit $last.run
    $priorLog=Get-DeploymentPath $last.run 'checkpoints.jsonl'
    Assert-NoReparseAncestor $priorLog
    $prior=Read-SourceOwner $priorLog
    Assert-SourceOwner $prior $source $last.commit $last.run
    if($prior.pid -ne $last.pid -or $prior.started -ne $last.started){
      # A retry can exit between appending its checkpoint and atomically
      # replacing the journal. Only the same inactive run may close the gap.
      if($last.run -ine $Output){throw 'Retained owner no longer matches its run.'}
      Assert-StageInactive $prior
      $witness=Read-SourceOwner $priorLog $last
      Assert-SourceOwner $witness $source $last.commit $last.run
    }
    Assert-StageInactive $last
    if(Test-Path -LiteralPath $source){
      Assert-NoReparseAncestor (Join-Path $source '.git')
      $from=Get-SourceGit $source @('rev-parse','HEAD')
      if($from -cne $last.commit -and !($record.state -ceq 'active' -and $from -ceq $record.from)){
        throw 'Unexpected retained Git revision.'
      }
      $null=Assert-RegisteredSource $source $from
      if(Get-SourceGit $source @('-c','core.autocrlf=false','status','--porcelain','--untracked-files=all')){
        throw 'Dirty retained checkout. Preserve it for inspection.'
      }
    } elseif($record.state -ceq 'idle' -or $record.from){
      throw 'Retained checkout missing. Preserve its ownership evidence.'
    }
  } elseif(@(Get-ChildItem -LiteralPath $root -Force | Where-Object {$_.Name -ne '.source.lock'}).Count){
    throw 'Unowned retained checkout. Preserve it for inspection.'
  }
  if(!$from -and (Get-SourceRegistration $source $Owner.commit)){throw 'Retained registration exists without a checkout.'}
  Write-RunEvent @{type='source-owner';owner=$Owner}
  Save-RetainedOwner $Owner 'active' $from
  if($from -and $from -cne $Owner.commit){
    Run 'git.exe' @('-C',$source,'-c','core.autocrlf=false','checkout','--detach','--no-overwrite-ignore',$Owner.commit,'--')
    $script:sourceRecreated=$true
  }
  Write-RunEvent @{type='source-transfer';previous=$from;commit=$Owner.commit;source=$source;at=[DateTime]::UtcNow.ToString('o')}
}
function Get-CommitBuildWorkRoot {
  # Default remains the canonical D: root; alternate roots are existing,
  # dedicated local work directories. Existing retained source locks and
  # owner.json still bind the exact checkout, run and cache.
  $configured=Get-Variable -Name LocalBuildWorkRoot -Scope Script -ErrorAction SilentlyContinue
  if(!$configured -or !$configured.Value){return [IO.Path]::GetFullPath('D:\repo\deliverables\work')}
  $root=Assert-LocalWindowsPath ([string]$configured.Value)
  if(!(Test-Path -LiteralPath $root -PathType Container) -or
     (Split-Path -Leaf $root.TrimEnd('\','/')) -ine 'work' -or
     $root.TrimEnd('\','/') -ieq [IO.Path]::GetPathRoot($root).TrimEnd('\','/')){
    throw 'Alternate LocalBuildWorkRoot requires an existing dedicated work directory on a fixed local drive.'
  }
  Assert-NoReparseAncestor $root
  return (Resolve-Path -LiteralPath $root -ErrorAction Stop).ProviderPath.TrimEnd('\','/')
}
function Set-RunBuildSource([switch]$Reuse) {
  $run=Assert-LocalWindowsPath $Output
  $work=Get-CommitBuildWorkRoot
  if([IO.Path]::GetDirectoryName($run) -ine $work -or !(Test-DeploymentDirectoryName $run)){
    throw "Commit builds require an approved release directory directly under $work."
  }
  $expected=if($Reuse){Get-RetainedSourcePath $run}else{Join-Path $run 'source'}
  if($BuildSource -and [IO.Path]::GetFullPath($BuildSource) -ine $expected){throw 'BuildSource differs from the selected source layout.'}
  Assert-NoReparseAncestor $expected
  foreach($protected in @($Repository,$BuildCache,$VersionState,$SetupExe,$UserProfile,$CredentialsEnv,$AcceptanceNodeModules,$BuildPython,$Node,$SignTool)){
    if(!$protected){continue}
    $full=[IO.Path]::GetFullPath($protected)
    if($full -ieq $run -or $full.StartsWith($run+[IO.Path]::DirectorySeparatorChar,[StringComparison]::OrdinalIgnoreCase) -or
        $full -ieq $expected -or $full.StartsWith($expected+[IO.Path]::DirectorySeparatorChar,[StringComparison]::OrdinalIgnoreCase)){
      throw 'Source retirement cannot contain a protected source/cache/ledger/release input.'
    }
  }
  $script:BuildSource=$expected
}
function Get-SourceGit([string]$Root,[string[]]$Arguments,[string]$Git='git.exe') {
  $value=& $Git -C $Root @Arguments
  if($LASTEXITCODE -ne 0){throw ('Native Git inspection failed: '+($Arguments -join ' '))}
  return ($value -join "`n").Trim()
}
function Update-GitHubMainSource([string]$Runtime,[string]$Git='git.exe') {
  if((Get-SourceGit $Runtime @('branch','--show-current') $Git) -cne 'main'){
    throw 'GitHub source sync requires checked-out Runtime main.'
  }
  if(Get-SourceGit $Runtime @('ls-files','--unmerged') $Git){throw 'Resolve existing Runtime merge conflicts before sync.'}
  if(Get-SourceGit $Runtime @('status','--porcelain','--untracked-files=all') $Git){
    throw 'Preserve dirty Runtime source and return it to WSL for review; no source changes were committed.'
  }
  $hermes=Join-Path $Runtime 'hermes-agent'
  if(!(Test-Path -LiteralPath $hermes)){throw 'Pinned Hermes submodule is unavailable.'}
  if(Get-SourceGit $hermes @('ls-files','--unmerged') $Git){throw 'Resolve existing Hermes merge conflicts before sync.'}
  if(Get-SourceGit $hermes @('status','--porcelain','--untracked-files=all') $Git){
    throw 'Preserve dirty Hermes source and return it to WSL for review; no source changes were committed.'
  }

  # Windows consumes only revisions already published by WSL to GitHub. A
  # unique local commit, dirty source or divergence is retained and refused.
  Run $Git @('-C',$Runtime,'fetch','--no-tags','origin','main')
  Run $Git @('-C',$Runtime,'merge','--ff-only','origin/main')
  $runtimeHead=Get-SourceGit $Runtime @('rev-parse','HEAD') $Git
  $remoteHead=Get-SourceGit $Runtime @('rev-parse','origin/main^{commit}') $Git
  if($runtimeHead -cne $remoteHead){
    throw 'Runtime main contains unique local commits; preserve them and reconcile from WSL before source sync.'
  }

  Run $Git @('-C',$Runtime,'submodule','sync','--','hermes-agent')
  Run $Git @('-C',$Runtime,'submodule','update','--init','--checkout','--','hermes-agent')
  $link=Get-SourceGit $Runtime @('ls-tree','HEAD','hermes-agent') $Git
  if($link -cnotmatch '^160000 commit ([a-f0-9]{40})\s+hermes-agent$'){
    throw 'Updated Runtime HEAD has no valid Hermes gitlink.'
  }
  $pinned=$Matches[1]
  if((Get-SourceGit $hermes @('rev-parse','HEAD') $Git) -cne $pinned){
    throw 'Hermes HEAD is not the Runtime-pinned gitlink after GitHub sync.'
  }
  if(Get-SourceGit $hermes @('status','--porcelain','--untracked-files=all') $Git){
    throw 'Pinned Hermes checkout is not clean after exact GitHub synchronization.'
  }
  return $pinned
}
function Sync-GitHubLatestSource([string]$Runtime,[string]$Operator) {
  if($WhatIfPreference){
    Write-Output 'PLAN_ONLY: preserve dirty or divergent Windows source and return it to WSL; otherwise fetch Runtime GitHub main, fast-forward only, and synchronize the exact Hermes gitlink. No source commit or push.'
    return $null
  }
  if(!$IsWindows){throw '-Latest requires native Windows PowerShell and Git for Windows.'}
  $expected='D:\repo\semantier-runtime'
  if([IO.Path]::GetFullPath($Runtime).TrimEnd('\') -ine $expected -or
      [IO.Path]::GetFullPath($Operator) -ine (Join-Path $expected 'hermes-agent\scripts\deploy-ecs.ps1')){
    throw '-Latest requires the canonical D:\repo\semantier-runtime checkout and operator.'
  }
  $null=Assert-LocalWindowsPath $Runtime
  Assert-NoReparseAncestor $Runtime
  foreach($name in @('GIT_DIR','GIT_WORK_TREE','GIT_COMMON_DIR','GIT_INDEX_FILE','GIT_OBJECT_DIRECTORY','GIT_ALTERNATE_OBJECT_DIRECTORIES')){
    if([Environment]::GetEnvironmentVariable($name,'Process')){throw ('Unset Git override before sync: '+$name)}
  }
  if($env:SEMANTIER_WSL_GIT_DISTRO){throw 'WSL Git is not supported by the native release workflow.'}
  $git=Get-ValidatedNativeGit
  Set-ReleaseEnvironment 'PATH' ((Split-Path -Parent $git)+';'+$env:PATH)
  $root=Get-SourceGit $Runtime @('rev-parse','--show-toplevel')
  if($root.Replace('\','/') -ine $expected.Replace('\','/')){throw 'Runtime Git top-level mismatch.'}
  if((Get-SourceGit $Runtime @('branch','--show-current')) -cne 'main'){
    throw 'GitHub sync requires checked-out Runtime main.'
  }
  $remote=Get-SourceGit $Runtime @('remote','get-url','origin')
  if($remote -cnotmatch '^(?:https://github\.com/|git@github\.com:|ssh://git@github\.com/)chris-han/semantier-runtime(?:\.git)?$'){
    throw 'origin is not the expected chris-han/semantier-runtime GitHub repository.'
  }
  $hermes=Join-Path $Runtime 'hermes-agent'
  $hermesRemote=Get-SourceGit $hermes @('remote','get-url','origin')
  if($hermesRemote -cnotmatch '^(?:https://github\.com/|git@github\.com:|ssh://git@github\.com/)chris-han/hermes-agent(?:\.git)?$'){throw 'Hermes origin is not the expected GitHub repository.'}
  $operatorHash=(Get-FileHash -LiteralPath $Operator -Algorithm SHA256).Hash
  Report-Status 'GitHub sync: fetch Runtime main, fast-forward only, and check out its exact Hermes gitlink.'
  $pinned=Update-GitHubMainSource $Runtime $git
  if((Get-FileHash -LiteralPath $Operator -Algorithm SHA256).Hash -cne $operatorHash){
    throw 'GitHub updated deploy-ecs.ps1. Re-run the same -Latest invocation to load the new operator before building.'
  }
  Report-Status ('GitHub sync PASS: Runtime '+(Get-SourceGit $Runtime @('rev-parse','HEAD'))+'; Hermes '+$pinned)
  return $pinned
}
function Assert-StageInactive($Owner) {
  # Never kill a process inferred from command text. Any possible stage use
  # defers retirement; the synchronous build/acceptance callers normally exit first.
  $processes=@(Get-CimInstance Win32_Process -ErrorAction Stop)
  foreach($process in $processes){
    if($process.ProcessId -eq $PID){continue}
    # Native Git can leave this operator's Windows console host alive. It owns
    # no source/cache bytes; keep all other child and previous-owner checks.
    if($IsWindows -and $Owner.pid -eq $PID -and $process.ParentProcessId -eq $PID -and
      $process.ExecutablePath -ieq (Join-Path $env:WINDIR 'System32/conhost.exe') -and
      (!$process.CommandLine -or $process.CommandLine.IndexOf($Owner.source,[StringComparison]::OrdinalIgnoreCase) -lt 0)){continue}
    if(($process.ProcessId -eq $Owner.pid -and $process.CreationDate.ToUniversalTime().ToString('o') -ceq $Owner.started) -or
       ($process.ParentProcessId -eq $Owner.pid -and $process.CreationDate.ToUniversalTime() -ge [datetime]$Owner.started) -or
       ($process.ExecutablePath -and $process.ExecutablePath.StartsWith($Owner.source+'\',[StringComparison]::OrdinalIgnoreCase)) -or
       ($process.CommandLine -and $process.CommandLine.IndexOf($Owner.source,[StringComparison]::OrdinalIgnoreCase) -ge 0)){
      throw "Stage may have active children or an active previous operator ($($process.ProcessId) $($process.Name)); cleanup/recovery deferred."
    }
  }
}
function Remove-SupersededUnsignedInput([string]$Run) {
  # Only the obsolete unsigned input is disposable. Signed/cache/history stay.
  $Run=[IO.Path]::GetFullPath($Run)
  if($Run -ine [IO.Path]::GetFullPath($SupersededBuildOutput) -or $Run -ieq [IO.Path]::GetFullPath($Output) -or
     (Split-Path -Parent $Run) -ine 'D:\repo\deliverables\work' -or
     !(Test-DeploymentDirectoryName $Run)){
    throw 'Explicit superseded native build run required'
  }
  foreach($name in @('result.json','checkpoints.jsonl','unsigned.msix','SemantierAgent.msix','setup-download\SemantierAgent.msix')){
    Assert-NoReparseAncestor (Get-DeploymentPath $Run $name)
  }
  $priorBytes=[IO.File]::ReadAllText((Get-DeploymentPath $Run 'result.json'))
  $prior=$priorBytes|ConvertFrom-Json
  if($prior.result -cne 'STOP' -or $prior.publication -cne 'NOT_STARTED' -or $prior.ossFullTransferCount -ne 1 -or
     [Version]$prior.plan.version -ge [Version]$ExpectedVersion -or $prior.unsignedSha256 -cnotmatch '^[a-f0-9]{64}$' -or
     $prior.sha256 -cnotmatch '^[a-f0-9]{64}$') {throw 'Superseded run is not an unpublished failed candidate'}
  $owner=$null
  foreach($line in [IO.File]::ReadAllLines((Get-DeploymentPath $Run 'checkpoints.jsonl'))){
    if($line -notmatch '"type"\s*:\s*"source-owner"\s*[,}]'){continue}
    $event=$line|ConvertFrom-Json
    if($event.type -ceq 'source-owner'){$owner=$event.owner}
  }
  if($owner){
    foreach($name in @('run','source','repository','cache')){$owner.$name=[IO.Path]::GetFullPath([string]$owner.$name)}
  }
  if(!$owner -or $owner.kind -cne 'native-git-worktree-v1' -or $owner.run -ine $Run -or
     $owner.source -ine (Get-DeploymentPath $Run 'source') -or $owner.repository -ine [IO.Path]::GetFullPath($Repository) -or
     $owner.cache -ine [IO.Path]::GetFullPath($BuildCache) -or $owner.commit -cne $prior.plan.sourceCommit){throw 'Superseded source owner differs'}
  $leases=[Collections.Generic.List[IDisposable]]::new()
  try {
    foreach($path in @((Get-DeploymentPath $Run '.source.lock'),(Join-Path $BuildCache '.desktop-build.lock'))){
      Assert-NoReparseAncestor $path
      $lease=[IO.File]::Open($path,'OpenOrCreate','ReadWrite','None');$leases.Add($lease);$lease.Lock(0,1)
    }
    Assert-StageInactive $owner
    if([IO.File]::ReadAllText((Get-DeploymentPath $Run 'result.json')) -cne $priorBytes){throw 'Superseded receipt changed before retirement'}
    foreach($path in @((Get-DeploymentPath $Run 'SemantierAgent.msix'),(Get-DeploymentPath $Run 'setup-download\SemantierAgent.msix'))){
      if((Hash $path) -cne $prior.sha256){throw 'Required signed/cache recovery bytes differ'}
      Require-Signature $path
    }
    $unsigned=Get-DeploymentPath $Run 'unsigned.msix'
    if(!(Test-Path -LiteralPath $unsigned -PathType Leaf)){return}
    if((Hash $unsigned) -cne $prior.unsignedSha256){throw 'Obsolete unsigned input differs'}
    $before=(Get-PSDrive D).Free
    $event=@{type='superseded-unsigned-retirement';at=[DateTime]::UtcNow.ToString('o');path=$unsigned;sha256=$prior.unsignedSha256;replacementVersion=$ExpectedVersion;state='INTENT_SIGNED_AND_CACHE_PRESERVED'}
    [IO.File]::AppendAllText((Get-DeploymentPath $Run 'checkpoints.jsonl'),(($event|ConvertTo-Json -Compress)+"`n"),$utf8)
    [IO.File]::Delete($unsigned)
    $event.state='REMOVED';$event.freeBytesBefore=$before;$event.freeBytesAfter=(Get-PSDrive D).Free
    [IO.File]::AppendAllText((Get-DeploymentPath $Run 'checkpoints.jsonl'),(($event|ConvertTo-Json -Compress)+"`n"),$utf8)
    return $event
  } finally {foreach($lease in $leases){$lease.Dispose()}}
}

function Read-SourceOwner([string]$Log=$script:statusLog,$Witness=$null) {
  $last=$null
  foreach($line in [IO.File]::ReadLines($Log)){
    if($line -notmatch '"type"\s*:\s*"source-owner"\s*[,}]'){continue}
    try{$event=$line | ConvertFrom-Json -ErrorAction Stop}catch{continue}
    if($event.type -ceq 'source-owner' -and (!$Witness -or
       ($event.owner.pid -eq $Witness.pid -and $event.owner.started -eq $Witness.started))){
      $last=$event.owner
    }
  }
  return $last
}
function Assert-SourceOwner($Owner,[string]$Source,[string]$Revision,[string]$Run=$Output) {
  if(!$Owner -or $Owner.kind -cne 'native-git-worktree-v1' -or $Owner.run -ine $Run -or
    $Owner.source -ine $Source -or $Owner.repository -ine $Repository -or $Owner.cache -ine $BuildCache -or $Owner.commit -cne $Revision){
    throw 'Source ownership differs; preserve the foreign stage and inspect the run.'
  }
  Assert-NoReparseAncestor $Source
}
function Get-SourceRegistration([string]$Source,[string]$Revision) {
  $records=(Get-SourceGit $Repository @('worktree','list','--porcelain')) -split "`n`n"
  $registrations=@($records | Where-Object {($_ -split "`n")[0] -ieq ('worktree '+$Source.Replace('\','/'))})
  if(!$registrations.Count){return $null}
  if($registrations.Count -ne 1 -or $registrations[0] -notmatch '(?:\n)detached(?:\n|$)' -or
    $registrations[0] -notmatch ('(?:\n)HEAD '+$Revision+'(?:\n|$)') -or $registrations[0] -match '(?:\n)locked'){
    throw 'Exact detached stage registration differs or is locked.'
  }
  return $registrations[0]
}
function Assert-RegisteredSource([string]$Source,[string]$Revision) {
  if(!(Test-Path -LiteralPath (Join-Path $Source '.git') -PathType Leaf)){throw 'Expected a linked-worktree .git file.'}
  Assert-NoReparseAncestor (Join-Path $Source '.git')
  if((Get-SourceGit $Source @('rev-parse','--show-toplevel')).Replace('\','/') -ine $Source.Replace('\','/')){throw 'Stage Git root differs from the owned source.'}
  $common=Get-SourceGit $Repository @('rev-parse','--path-format=absolute','--git-common-dir')
  if($IsWindows){$null=Assert-LocalWindowsPath $common;Assert-NoReparseAncestor $common}
  $actual=Get-SourceGit $Source @('rev-parse','--path-format=absolute','--git-common-dir')
  if($actual -ine $common -or (Test-Path -LiteralPath (Join-Path $common 'objects/info/alternates'))){throw 'Stage must share the Hermes common directory without alternates.'}
  if((Get-SourceGit $Source @('rev-parse','HEAD')) -cne $Revision){throw 'Stage commit differs from the exact pinned SHA.'}
  if(!(Get-SourceRegistration $Source $Revision)){throw 'Exact detached stage registration is missing.'}
  return $common
}
function Get-PinnedResidueJunction([string]$Root,$Item) {
  # npm workspace junctions may survive Git retirement. Never follow them.
  if(!$IsWindows -or !$Item.PSIsContainer -or $Item.LinkType -cne 'Junction') {throw 'Linked residue is not recoverable.'}
  $relative=[IO.Path]::GetRelativePath($Root,$Item.FullName).Replace('\','/')
  if($relative -ceq 'apps/desktop/node_modules/.cache/hermes-react-compiler'){
    # The maintained Initialize-ReactCompilerCache creates this one shared
    # cache junction. Preserve the link; never walk or adopt its target.
    $target=[IO.Path]::GetFullPath((Join-Path $BuildCache 'react-compiler/desktop'))
    if(@($Item.Target).Count -ne 1 -or [string]$Item.Target -ine $target){throw 'Compiler residue junction escapes its maintained cache.'}
    Assert-NoReparseAncestor $target
    return $target
  }
  if(!$relative.StartsWith('node_modules/',[StringComparison]::Ordinal)){throw 'Linked residue is not recoverable.'}
  $lock=Get-SourceGit $Repository @('show',($Commit+':package-lock.json')) | ConvertFrom-Json -AsHashtable
  $pin=$lock.packages[$relative]
  if(!$pin -or !$pin.ContainsKey('link') -or !$pin.link -or !$pin.ContainsKey('resolved') -or
     [IO.Path]::IsPathRooted($pin.resolved)){throw 'Unpinned residue junction.'}
  $source=[IO.Path]::GetFullPath($BuildSource).TrimEnd('\')
  $target=[IO.Path]::GetFullPath((Join-Path $source $pin.resolved))
  if(!$target.StartsWith($source+'\',[StringComparison]::OrdinalIgnoreCase) -or
     $target.StartsWith($source+'\node_modules\',[StringComparison]::OrdinalIgnoreCase) -or
     @($Item.Target).Count -ne 1 -or [string]$Item.Target -ine $target){throw 'Residue junction escapes its pinned workspace.'}
  Assert-NoReparseAncestor $target
  return $target
}
function Get-ResidueInventory([string]$Root) {
  Assert-NoReparseAncestor $Root
  $top=@(Get-ChildItem -LiteralPath $Root -Force)
  $hasApps=@($top|Where-Object Name -CEQ 'apps').Count -eq 1
  $modules=@($top|Where-Object Name -CEQ 'node_modules')
  if($top.Count -ne (1+[int]$hasApps) -or $modules.Count -ne 1 -or !$modules[0].PSIsContainer){
    throw 'Recovery accepts only generated node_modules and the pinned compiler cache scaffold.'
  }
  if($hasApps){
    $path=Join-Path $Root 'apps'
    foreach($name in @('desktop','node_modules','.cache','hermes-react-compiler')){
      $item=Get-Item -LiteralPath $path -Force
      if(!$item.PSIsContainer -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -or $item.LinkType){throw 'Unexpected compiler residue scaffold.'}
      $children=@(Get-ChildItem -LiteralPath $path -Force)
      if($children.Count -ne 1 -or $children[0].Name -cne $name){throw 'Unexpected compiler residue scaffold.'}
      $path=Join-Path $path $name
    }
    $null=Get-PinnedResidueJunction $Root (Get-Item -LiteralPath $path -Force)
  }
  $pending=[Collections.Generic.Stack[string]]::new();$pending.Push($Root)
  $entries=[Collections.Generic.List[string]]::new()
  while($pending.Count){
    $path=$pending.Pop();$item=Get-Item -LiteralPath $path -Force
    $linked=($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -or $item.LinkType
    $target=if($linked){Get-PinnedResidueJunction $Root $item}else{''}
    if($IsWindows){
      $sid=[Security.Principal.WindowsIdentity]::GetCurrent().User.Value
      if((Get-Acl -LiteralPath $path).GetOwner([Security.Principal.SecurityIdentifier]).Value -cne $sid){throw 'Foreign residue ownership.'}
    }
    $relative=[IO.Path]::GetRelativePath($Root,$path)
    if($linked){$entries.Add('J '+$relative+' '+$target);continue}
    if($item.PSIsContainer){
      $entries.Add('D '+$relative)
      foreach($child in Get-ChildItem -LiteralPath $path -Force){$pending.Push($child.FullName)}
    } else {$entries.Add('F '+$relative+' '+$item.Length+' '+(Hash $path))}
  }
  $sorted=$entries.ToArray();[Array]::Sort($sorted,[StringComparer]::Ordinal)
  return [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData([Text.Encoding]::UTF8.GetBytes(($sorted | ConvertTo-Json -Compress))))
}
function Assert-ResidueBindings([string]$Source,[string]$Revision) {
  if([IO.Path]::GetFullPath($Source) -cne (Join-Path ([IO.Path]::GetFullPath($Output)) 'source')){throw 'Recovery source/run mismatch.'}
  if($IsWindows -and (Get-Acl -LiteralPath $Output).GetOwner([Security.Principal.SecurityIdentifier]).Value -cne
    [Security.Principal.WindowsIdentity]::GetCurrent().User.Value){throw 'Foreign run ownership.'}
  $record=Read-CommitBuild $script:statusLog
  if(!$record -or $record.commit -cne $Revision -or $record.source -ine $Source -or $record.cache -ine $BuildCache -or
    $record.stage -cne 'reserved' -or $record.version -cnotmatch '^0\.0\.[1-9][0-9]*$') {throw 'Recovery requires the original interrupted reservation.'}
  foreach($pair in @{request='channel-request.json';prepared='desktop-job/prepared.json';msix='unsigned.msix'}.GetEnumerator()){
    if([IO.Path]::GetFullPath($record.($pair.Key)) -ine (Get-DeploymentPath $Output $pair.Value)){throw 'Recovery build input escaped the run.'}
  }
  Assert-NoReparseAncestor $VersionState
  Assert-NoReparseAncestor $record.request
  $ledger=Get-Content -LiteralPath $VersionState -Raw | ConvertFrom-Json
  $request=Get-Content -LiteralPath $record.request -Raw | ConvertFrom-Json
  if($ledger.kind -cne 'semantier-windows-build-version-v1' -or $ledger.sourceCommit -cne $Revision -or
    $ledger.version -cne $record.version -or $request.commit -cne $Revision -or $request.version -cne $record.version -or
    $request.publicBase -cne $record.publicBase -or $request.buildId -cnotmatch '^(?:[a-f0-9]{32}|(?:0|[1-9][0-9]{0,4})(?:\.(?:0|[1-9][0-9]{0,4})){3})$' -or
    $request.buildId -cne $BuildId -or $request.sequence -ne [int]($record.version.Split('.')[2])){throw 'Recovery reservation/request identity mismatch.'}
  $protected=[ordered]@{}
  foreach($path in @($VersionState,$record.request,$record.prepared,$record.msix,(Get-DeploymentPath $Output 'result.json'),
    $RecoveryMsix,$ChannelRecoveryMsix,$ProfileSampleManifest,$CriticalFileManifest)){
    if(!$path){continue}
    Assert-NoReparseAncestor $path
    if(Test-Path -LiteralPath $path){$protected[[IO.Path]::GetFullPath($path)]=Hash $path}
    else {$protected[[IO.Path]::GetFullPath($path)]='ABSENT'}
  }
  return ([ordered]@{run=$Output;source=$Source;commit=$Revision;version=$record.version;buildId=$request.buildId;
    repository=$Repository;cache=$BuildCache;protected=$protected} | ConvertTo-Json -Compress -Depth 8)
}
function Assert-NoResidueRegistration([string]$Source) {
  foreach($line in (Get-SourceGit $Repository @('worktree','list','--porcelain')) -split "`n"){
    if(!$line.StartsWith('worktree ')){continue}
    $path=[IO.Path]::GetFullPath($line.Substring(9)).TrimEnd([IO.Path]::DirectorySeparatorChar)
    $stage=[IO.Path]::GetFullPath($Source).TrimEnd([IO.Path]::DirectorySeparatorChar)
    if($path -ieq $stage -or $path.StartsWith($stage+[IO.Path]::DirectorySeparatorChar,[StringComparison]::OrdinalIgnoreCase) -or
      $stage.StartsWith($path+[IO.Path]::DirectorySeparatorChar,[StringComparison]::OrdinalIgnoreCase)){throw 'Conflicting residue worktree registration.'}
  }
}
function Restore-OwnedSourceResidue($Owner,[string]$Source,[string]$Revision) {
  # This is a transition of the existing source owner, not a dependency cache.
  Assert-SourceOwner $Owner $Source $Revision
  if(!$script:sourceLease){throw 'Recovery requires the exclusive source lease.'}
  $leases=@()
  try {
    foreach($path in @((Get-DeploymentPath $Output '.residue-recovery.lock'),(Join-Path $BuildCache '.desktop-build.lock'))){
      Assert-NoReparseAncestor $path
      $lease=[IO.File]::Open($path,'OpenOrCreate','ReadWrite','None');$leases+=,$lease
      $lease.Lock(0,1)
    }
    Assert-StageInactive $Owner
    $binding=Assert-ResidueBindings $Source $Revision
    $preserved=Get-DeploymentPath $Output 'source-residue/source'
    Assert-NoReparseAncestor $preserved
    $intent=$null;$complete=$false
    foreach($line in [IO.File]::ReadLines($script:statusLog)){
      if($line -notmatch '"type"\s*:\s*"source-residue-recovery"'){continue}
      try{$event=$line | ConvertFrom-Json -ErrorAction Stop}catch{continue}
      if($event.phase -ceq 'intent'){
        if($intent){throw 'Multiple residue intents; preserve and inspect.'}
        $intent=$event
      } elseif($event.phase -ceq 'preserved'){
        if(!$intent -or $complete -or $event.binding -cne $intent.binding -or $event.inventory -cne $intent.inventory -or
          $event.destination -cne $intent.destination){throw 'Conflicting residue completion.'}
        $complete=$true
      }
      else {throw 'Unknown residue recovery event.'}
    }
    if($intent){
      if($intent.binding -cne $binding -or $intent.destination -cne $preserved){throw 'Recovery inputs changed.'}
      $bytes=[IO.File]::ReadAllBytes($script:statusLog)
      if($bytes.Length -lt $intent.logLength){throw 'Historical checkpoints truncated.'}
      $prefix=[byte[]]::new($intent.logLength);[Array]::Copy($bytes,$prefix,$prefix.Length)
      if([Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($prefix)) -cne $intent.logSha256){throw 'Historical checkpoints changed.'}
    } else {
      if(Test-Path -LiteralPath (Split-Path -Parent $preserved)){throw 'Unowned preservation directory.'}
      Assert-NoResidueRegistration $Source
      $inventory=Get-ResidueInventory $Source
      $bytes=[IO.File]::ReadAllBytes($script:statusLog)
      $intent=[pscustomobject]@{type='source-residue-recovery';phase='intent';at=[DateTime]::UtcNow.ToString('o');
        binding=$binding;destination=$preserved;inventory=$inventory;logLength=$bytes.Length;
        logSha256=[Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($bytes))}
      Write-RunEvent $intent
    }
    if(Test-Path -LiteralPath $preserved){
      if((Get-ResidueInventory $preserved) -cne $intent.inventory){throw 'Preserved residue changed.'}
      if(Test-Path -LiteralPath $Source){
        $null=Assert-RegisteredSource $Source $Revision
        if(Get-SourceGit $Source @('status','--porcelain','--untracked-files=all')){throw 'Reconstructed source is dirty.'}
      } elseif(Get-SourceRegistration $Source $Revision){throw 'Conflicting recovery registration.'}
    } else {
      if($complete){throw 'Recovery state conflicts.'}
      Assert-NoResidueRegistration $Source
      if((Get-ResidueInventory $Source) -cne $intent.inventory){throw 'Residue changed after intent.'}
      if($binding -cne (Assert-ResidueBindings $Source $Revision)){throw 'Protected inputs changed.'}
      Assert-StageInactive $Owner
      $null=[IO.Directory]::CreateDirectory((Split-Path -Parent $preserved))
      # Same-run directory rename preserves every generated byte; never delete.
      [IO.Directory]::Move($Source,$preserved)
    }
    if(!$complete){Write-RunEvent @{type='source-residue-recovery';phase='preserved';at=[DateTime]::UtcNow.ToString('o');
      binding=$binding;destination=$preserved;inventory=$intent.inventory;dependencies='NOT_REUSED_UNVERIFIED'}}
  } finally {foreach($lease in $leases){$lease.Dispose()}}
}
function Initialize-LocalBuildSource([string]$Source,[string]$Revision) {
  if($WhatIfPreference){return}
  $preparing=Start-DeploymentTimer
  if($Revision -cnotmatch '^[a-f0-9]{40}$'){throw 'Exact source SHA required.'}
  if($Source -ine $BuildSource){throw 'Stage must be the selected run source.'}
  Assert-NoReparseAncestor $Source
  $script:statusLog=Get-DeploymentPath $Output 'checkpoints.jsonl'
  if(!$script:sourceLease){
    Initialize-DeploymentDirectory $Output
    $lock=Get-DeploymentPath $Output '.source.lock'
    Assert-NoReparseAncestor $lock
    $script:sourceLease=[IO.File]::Open($lock,'OpenOrCreate','ReadWrite','None')
    if(!(Test-Path -LiteralPath $script:statusLog)){[IO.File]::WriteAllText($script:statusLog,'')}
    Assert-NoReparseAncestor $script:statusLog
    $retained=$Source -ieq (Get-RetainedSourcePath $Output)
    $previous=Read-SourceOwner
    if($previous){Assert-SourceOwner $previous $Source $Revision;Assert-StageInactive $previous}
    elseif((!$retained -and (Test-Path -LiteralPath $Source)) -or (Get-Item -LiteralPath $script:statusLog).Length -gt 0 -or
      @(Get-ChildItem -LiteralPath $Output -Force | Where-Object {$_.Name -notin @('.source.lock','checkpoints.jsonl') -and !(
          (Get-ReleaseDirectoryVersion $Output) -and $_.Name -in @('packaging','product','records','baseline') -and
          !@(Get-ChildItem -LiteralPath $_.FullName -Force | Where-Object {
            $_.FullName -notin @($script:statusLog,(Get-DeploymentPath $Output 'native-preflight.json'),(Join-Path $Output 'baseline\SemantierAgent.msix'))
          }).Count)}).Count){
      throw 'Occupied run/source has no workflow ownership; preserve it.'
    }
    if(!$retained -and $previous -and ((Test-Path -LiteralPath (Get-DeploymentPath $Output 'source-residue')) -or
      ((Test-Path -LiteralPath $Source) -and !(Test-Path -LiteralPath (Join-Path $Source '.git'))))){
      if(Get-AuthenticatedToolingContinuation){Restore-ToolingContinuationResidue $previous $Source $Revision}
      else {Restore-OwnedSourceResidue $previous $Source $Revision}
    }
    if(!$retained -and (Test-Path -LiteralPath $Source)){
      $null=Assert-RegisteredSource $Source $Revision
      if(Get-SourceGit $Source @('status','--porcelain','--untracked-files=all')){throw 'Recovered stage has source changes; preserve and inspect.'}
    }
    $self=Get-Process -Id $PID
    $owner=[ordered]@{kind='native-git-worktree-v1';run=$Output;source=$Source;repository=$Repository;
      commit=$Revision;cache=$BuildCache;pid=$PID;started=$self.StartTime.ToUniversalTime().ToString('o')}
    if($retained){Open-RetainedSource $owner}
    else{Write-RunEvent @{type='source-owner';owner=$owner}}
    $script:sourceOwner=$owner
  }
  Assert-SourceOwner $script:sourceOwner $Source $Revision
  if(Test-Path -LiteralPath $Source){
    $null=Assert-RegisteredSource $Source $Revision
    $dirty=Get-SourceGit $Source @('status','--porcelain','--untracked-files=all')
    if($dirty){throw 'Recovered stage has source changes; preserve and inspect before rebuilding.'}
  } else {
    # Repair only this owned, exact-SHA registration after an interrupted
    # retirement. Never prune unrelated registrations.
    if(Get-SourceRegistration $Source $Revision){
      if($script:retainedLease){throw 'Shared worktree registration cannot be retired during preparation.'}
      Run 'git.exe' @('-C',$Repository,'worktree','remove','--force',$Source)
    }
    Run 'git.exe' @('-C',$Repository,'-c','core.autocrlf=false','worktree','add','--detach',$Source,$Revision)
    # A submodule repository can carry a maintained-checkout core.worktree in
    # its common config. Give this linked stage its own root before validating
    # the registration; never change the maintained checkout's configuration.
    $reported=[IO.Path]::GetFullPath((Get-SourceGit $Source @('rev-parse','--show-toplevel')))
    if($reported -ine [IO.Path]::GetFullPath($Source)){
      Run 'git.exe' @('-C',$Source,'config','--worktree','core.worktree',$Source)
    }
    $script:sourceRecreated=$true
  }
  $common=Assert-RegisteredSource $Source $Revision
  Write-RunEvent @{type='source-verified';source=$Source;commit=$Revision;commonDir=$common;binding=$script:SourceBinding;
    operation=(Stop-DeploymentTimer $preparing)}
}
function Remove-FailedPreparationFiles([string]$Run,[string]$Revision,[switch]$Unpacked) {
  # Reclaim only ignored generated files of an unpublished failed preparation.
  # Never remove source, registration, cache links, signed bytes or checkpoints.
  $Run=[IO.Path]::GetFullPath($Run)
  if([IO.Path]::GetDirectoryName($Run) -ine (Get-CommitBuildWorkRoot) -or
     !(Test-DeploymentDirectoryName $Run) -or
     $Revision -cnotmatch '^[a-f0-9]{40}$'){throw 'Explicit failed run and revision required'}
  Assert-NoReparseAncestor $Run
  $lease=[IO.File]::Open((Get-DeploymentPath $Run '.source.lock'),'Open','ReadWrite','None')
  try {
    $result=Get-Content -Raw -LiteralPath (Get-DeploymentPath $Run 'result.json') | ConvertFrom-Json
    if($result.result -cne 'STOP' -or $result.commit -cne $Revision -or
       $result.signing -cne 'NOT_RUN' -or $result.installation -cne 'NOT_RUN' -or
       $result.publication -cne 'NOT_RUN'){throw 'Only an unsigned unpublished preparation failure is reclaimable'}
    $log=Get-DeploymentPath $Run 'checkpoints.jsonl';$owner=$null
    foreach($line in [IO.File]::ReadLines($log)){
      if($line -match '"type"\s*:\s*"source-owner"'){$owner=($line|ConvertFrom-Json).owner}
    }
    $source=Get-DeploymentPath $Run 'source'
    if(!$owner -or $owner.kind -cne 'native-git-worktree-v1' -or $owner.run -ine $Run -or
       $owner.source -ine $source -or $owner.commit -cne $Revision){throw 'Failed preparation owner differs'}
    if($owner.repository -ine $Repository -or
       (Get-SourceGit $source @('rev-parse','--show-toplevel')).Replace('/','\') -ine $source){throw 'Exact registered source root differs'}
    if((Get-SourceGit $source @('rev-parse','HEAD')) -cne $Revision -or
       (Get-SourceGit $source @('status','--porcelain','--untracked-files=all'))){throw 'Failed source must remain exact and clean'}
    foreach($process in @(Get-CimInstance Win32_Process)){
      if($process.ProcessId -eq $PID){continue}
      if(($process.ProcessId -eq $owner.pid -and $process.CreationDate.ToUniversalTime().ToString('o') -ceq $owner.started) -or
         ($process.ParentProcessId -eq $owner.pid -and $process.CreationDate.ToUniversalTime() -ge [datetime]$owner.started) -or
         ($process.CommandLine -and $process.CommandLine.IndexOf($source,[StringComparison]::OrdinalIgnoreCase) -ge 0) -or
         ($process.ExecutablePath -and $process.ExecutablePath.StartsWith($source+'\',[StringComparison]::OrdinalIgnoreCase))){throw 'Failed source remains in use'}
    }
    $targets=@('node_modules','apps/desktop/build/agent-payload');$retainedMsix=$null;$retainedHash=$null
    if($Unpacked){
      $build=Read-CommitBuild $log
      if(!$build -or $build.commit -cne $Revision -or $build.stage -cne 'reserved' -or
         $build.version -cnotmatch '^0\.0\.[1-9][0-9]*$'){throw 'Original incomplete copy reservation required'}
      $retainedMsix=Join-Path $source ("apps/desktop/release/SemantierAgent-$($build.version)-win-x64.msix")
      Assert-NoReparseAncestor $retainedMsix
      Add-Type -AssemblyName System.IO.Compression.FileSystem
      $archive=[IO.Compression.ZipFile]::OpenRead($retainedMsix)
      try {
        [xml]$manifest=Read-ZipText $archive 'AppxManifest.xml'
        $stamp=Read-ZipText $archive 'app/resources/install-stamp.json'|ConvertFrom-Json
        if($manifest.Package.Identity.Name -cne 'Semantier.Agent.Acceptance' -or
           $manifest.Package.Identity.Version -cne ($build.version+'.0') -or
           $manifest.Package.Identity.Publisher -cne 'CN=Semantier Technology, O=Semantier Technology' -or
           $stamp.commit -cne $Revision -or $stamp.dirty -or $archive.GetEntry('AppxSignature.p7x')){throw 'Retained unsigned package source/identity differs'}
      } finally {$archive.Dispose()}
      $retainedHash=Hash $retainedMsix
      $targets=@('apps/desktop/release/win-unpacked','node_modules')
      $partial=Get-DeploymentPath $Run 'unsigned.msix'
      if(Test-Path -LiteralPath $partial){
        Assert-NoReparseAncestor $partial
        if((Get-Item -LiteralPath $partial).Length -ge (Get-Item -LiteralPath $retainedMsix).Length){throw 'Copy is not an incomplete duplicate'}
        $remaining=(Get-Item -LiteralPath $partial).Length
        $stream=[IO.File]::OpenRead($retainedMsix)
        $prefix=[Security.Cryptography.IncrementalHash]::CreateHash([Security.Cryptography.HashAlgorithmName]::SHA256)
        try {
          $buffer=[byte[]]::new(1048576)
          while($remaining -gt 0){
            $read=$stream.Read($buffer,0,[int][Math]::Min($buffer.Length,$remaining))
            if($read -le 0){throw 'Retained package truncated'}
            $prefix.AppendData($buffer,0,$read);$remaining-=$read
          }
          if([Convert]::ToHexString($prefix.GetHashAndReset()).ToLowerInvariant() -cne (Hash $partial)){throw 'Incomplete copy differs from retained package; preserve for diagnosis'}
        } finally {$stream.Dispose();$prefix.Dispose()}
        [IO.File]::Delete($partial)
      }
    }
    $bytes=0L;$files=0;$skippedLinks=0
    foreach($relative in $targets){
      if((Get-SourceGit $source @('check-ignore',$relative)).Replace('\','/') -cne $relative){throw 'Generated target is not Git-ignored'}
      $target=Join-Path $source $relative
      Assert-NoReparseAncestor $target
      if(!(Test-Path -LiteralPath $target)){continue}
      $pending=[Collections.Generic.Stack[string]]::new();$pending.Push($target)
      while($pending.Count){
        $directory=$pending.Pop();Assert-NoReparseAncestor $directory
        foreach($entry in [IO.DirectoryInfo]::new($directory).EnumerateFileSystemInfos()){
          if($entry.Attributes -band [IO.FileAttributes]::ReparsePoint){$skippedLinks++;continue}
          if($entry.Attributes -band [IO.FileAttributes]::Directory){$pending.Push($entry.FullName);continue}
          $bytes+=$entry.Length;$entry.Attributes=$entry.Attributes -band (-bnot [IO.FileAttributes]::ReadOnly)
          $entry.Delete();$files++
        }
      }
    }
    if($retainedMsix -and (Hash $retainedMsix) -cne $retainedHash){throw 'Retained package changed during reclaim'}
    $record=@{retainedUnsignedMsix=$retainedMsix;retainedUnsignedSha256=$retainedHash;type='failed-preparation-reclaim';at=[DateTime]::UtcNow.ToString('o');run=$Run;commit=$Revision;
      bytes=$bytes;files=$files;preservedLinks=$skippedLinks;source='PRESERVED';cache='UNTOUCHED';publication='NOT_RUN'}
    [IO.File]::AppendAllText($log,(($record|ConvertTo-Json -Compress)+"`n"),[Text.UTF8Encoding]::new($false))
    return $record
  } finally {$lease.Dispose()}
}

function Remove-OwnedBuildSource {
  if(!$script:sourceOwner){return 'NOT_CREATED'}
  try {
    Assert-SourceOwner $script:sourceOwner $BuildSource $Commit
    Assert-StageInactive $script:sourceOwner
    if(Test-Path -LiteralPath $BuildSource){
      $null=Assert-RegisteredSource $BuildSource $Commit
      $trackedChanges=Get-SourceGit $BuildSource @('status','--porcelain','--untracked-files=no')
      if($trackedChanges){throw 'Owned build worktree has tracked changes.'}
      if($BuildSource -ieq (Get-RetainedSourcePath $Output)){
        if(Get-SourceGit $BuildSource @('status','--porcelain','--untracked-files=all')){throw 'Untracked work in retained source.'}
        Save-RetainedOwner $script:sourceOwner 'idle' $Commit
        return 'RETAINED'
      }
      Run 'git.exe' @('-C',$Repository,'worktree','remove','--force',$BuildSource)
    }
    $listed=Get-SourceGit $Repository @('worktree','list','--porcelain')
    if((Test-Path -LiteralPath $BuildSource) -or ($listed -split "`n") -contains ('worktree '+$BuildSource.Replace('\','/'))){throw 'Stage or registration remains.'}
    return 'REMOVED'
  } catch {Write-Warning ('CLEANUP_DEFERRED: '+$_.Exception.Message);return ('CLEANUP_DEFERRED: '+$_.Exception.Message)}
}
function Reset-StalePreparation([string]$Prepared) {
  if(!$script:sourceRecreated -or !(Test-Path -LiteralPath $Prepared)){return}
  $expected=Get-DeploymentPath $Output 'desktop-job\prepared.json'
  if([IO.Path]::GetFullPath($Prepared) -ine $expected){throw 'Prepared receipt escaped the selected run.'}
  Assert-NoReparseAncestor $Prepared
  # The receipt may reference retired payload paths. Regenerate through the
  # existing builder; persistent native/npm/uv/toolchain caches are untouched.
  Remove-Item -LiteralPath $Prepared -Force
  Report-Status 'Retired source preparation invalidated; reusing verified persistent caches through the existing builder.'
}
function Report-Status([string]$Message) {
  $line = '[{0}] [+{1:0}s] {2}' -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $script:statusClock.Elapsed.TotalSeconds, $Message
  Write-Host $line
  if ($script:statusLog) { Write-RunEvent @{type='progress';at=[DateTime]::UtcNow.ToString('o');message=$Message} }
}
function Write-RunEvent($Event) {
  # Leading newline isolates a partial final record left by an interrupted write.
  $json=ConvertTo-Json -InputObject $Event -Depth 32 -Compress
  $deadline=[Diagnostics.Stopwatch]::StartNew()
  while($true) {
    try {
      [IO.File]::AppendAllText($script:statusLog,"`n"+$json+"`n",$utf8)
      return
    } catch [IO.IOException] {
      # Readers and other appenders can briefly deny write sharing on Windows.
      # Retry only contention, never permission, disk-space, or path errors.
      $code=$_.Exception.HResult -band 0xffff
      if($code -notin @(32,33) -or $deadline.Elapsed.TotalSeconds -ge 10){throw}
      Start-Sleep -Milliseconds 50
    }
  }
}
function Invoke-RetainedSetupVerifiers([string]$Setup,[string]$File) {
  # Execute the verifier embedded in the original signed Setup. No downloader,
  # package deployment, external code, or network package request is invoked.
  $program=[Reflection.Assembly]::LoadFrom($Setup).GetType('Program',$true)
  $flags=[Reflection.BindingFlags]'NonPublic,Static'
  $identity=$program.GetMethod('VerifyIdentity',$flags)
  $signature=$program.GetMethod('VerifySignature',$flags)
  if(!$identity -or !$signature){throw 'Pinned Setup verification methods unavailable'}
  $modules=$env:PSModulePath
  try {
    $env:PSModulePath=Join-Path $env:WINDIR 'System32\WindowsPowerShell\v1.0\Modules'
    $null=$identity.Invoke($null,@($File,$null))
    $null=$signature.Invoke($null,@($File))
  } finally {$env:PSModulePath=$modules}
}
function Confirm-OssCachedDownload([string]$Package,[string]$Metadata,$PriorOutcome) {
  if(!$OssCacheOnlyRecovery -or !$OssSetupQualification -or !$NativePublishOnly -or !$SkipLocalInstall -or $BuildMode -cne 'Prod'){
    throw 'Cache-only qualification requires explicit Prod no-install authorization'
  }
  if(!$script:checkpoints.ContainsKey('oss-setup-transfer-started') -or $receipt.ossFullTransferCount -ne 1){
    throw 'Original single Setup attempt is not recorded; no download permitted'
  }
  $folder=Get-DeploymentPath $Output 'setup-download';$download=Join-Path $folder 'SemantierAgent.msix'
  $proof=Join-Path $folder 'download-receipt.json'
  foreach($path in @($Package,$Metadata,$download,$SetupExe,$proof)){Assert-NoReparseAncestor $path}
  $lease=[IO.File]::Open((Get-DeploymentPath $Output '.oss-cache-recovery.lock'),'OpenOrCreate','ReadWrite','None')
  try {
    $manifest=(Get-Content -LiteralPath $Metadata -Raw|ConvertFrom-Json).manifest
    $artifact=$manifest.packages[0].artifact
    if($PriorOutcome.result -cnotin @('FAIL','STOP') -or $PriorOutcome.ossFullTransferCount -ne 1 -or
      $PriorOutcome.sha256 -cne $receipt.sha256 -or $PriorOutcome.plan.sourceCommit -cne $SourceCommit -or
      $PriorOutcome.plan.buildId -cne $BuildId -or $PriorOutcome.plan.version -cne $Version -or
      $manifest.request.buildId -cne $BuildId -or $manifest.request.commit -cne $SourceCommit -or
      $manifest.request.windowsVersion -cne $Version -or $artifact.sha256 -cne $receipt.sha256 -or
      (Get-Item -LiteralPath $download).Length -ne $artifact.size -or
      (Hash $download) -cne $receipt.sha256 -or (Hash $Package) -cne $receipt.sha256 -or
      (Hash $SetupExe) -cne $PriorOutcome.setupTransport.sha256){throw 'Retained cache/source/build/hash/Setup mismatch; no download permitted'}
    Require-Signature $SetupExe
    $manifestHash=Get-OssManifestHash $Metadata
    $binding=@{source=$SourceCommit;build=$BuildId;version=$Version;sha256=$receipt.sha256;
      manifestSha256=$manifestHash;channelSha256=$ExpectedChannelSha256;setupSha256=(Hash $SetupExe);
      originalAttemptAt=$script:checkpoints['oss-setup-transfer-started']}
    # Preserve the actual failure before any recovery result is written.
    Write-RunEvent @{type='oss-cache-recovery-verification';at=[DateTime]::UtcNow.ToString('o');binding=$binding;previousOutcome=$PriorOutcome}
    Invoke-RetainedSetupVerifiers $SetupExe $download
    # Keep the earlier COPY-era receipt as history; the unchanged byte owner
    # now writes a direct-publication receipt for the same immutable object.
    $staged=Get-DeploymentPath $Output 'oss-staged.json'
    if(Test-Path -LiteralPath $staged){
      Assert-NoReparseAncestor $staged
      $legacy=Get-Content -LiteralPath $staged -Raw|ConvertFrom-Json
      if(!$legacy.PSObject.Properties['storagePolicy']){
        if($legacy.buildId -cne $BuildId -or $legacy.key -cne $artifact.key -or
          $legacy.sha256 -cne $receipt.sha256 -or $legacy.size -ne $artifact.size){throw 'Legacy byte receipt differs from the retained candidate'}
        $preserved=Get-DeploymentPath $Output 'oss-staged-legacy.json'
        Assert-NoReparseAncestor $preserved
        if(Test-Path -LiteralPath $preserved){throw 'Conflicting legacy byte receipt history'}
        Write-RunEvent @{type='oss-direct-publication-handoff';at=[DateTime]::UtcNow.ToString('o');previous=$legacy;preserved=$preserved}
        Move-Item -LiteralPath $staged -Destination $preserved
      }
    }
    if(Test-Path -LiteralPath $proof){
      $result=Get-Content -LiteralPath $proof -Raw|ConvertFrom-Json
      if($result.qualificationMode -cne 'CACHE_ONLY_RECOVERY' -or $result.sha256 -cne $receipt.sha256 -or
        $result.manifestSha256 -cne $manifestHash -or $result.channelSha256 -cne $ExpectedChannelSha256 -or
        $result.buildId -cne $BuildId -or $result.setupSha256 -cne $binding.setupSha256){throw 'Conflicting cached qualification receipt'}
    } else {
      $result=[ordered]@{status='DOWNLOADED_VERIFIED_NOT_INSTALLED';selection='PINNED_STAGED_CANDIDATE';
        qualificationMode='CACHE_ONLY_RECOVERY';originalTransferOutcome='FAILED_POST_DOWNLOAD';
        producedAt=[DateTime]::UtcNow.ToString('o');originalAttemptAt=$binding.originalAttemptAt;
        manifestSha256=$manifestHash;channelSha256=$ExpectedChannelSha256;buildId=$BuildId;version=$Version;
        sha256=$receipt.sha256;sourceCommit=$SourceCommit;setupSha256=$binding.setupSha256;
        uri=('https://assets.semantier.cn/releases/channel-builds/'+$BuildId+'/SemantierAgent.msix');
        origin='https://assets.semantier.cn';signature='PINNED_SIGNER_VALID';
        # DownloadCore appends every successful body read exactly once. This is
        # reconstructed payload-byte evidence, not an original counter receipt.
        ossResponseBytes=[long]$artifact.size;cacheFileBytes=[long]$artifact.size;
        bodyByteEvidence='RECONSTRUCTED_APPEND_ONLY_OUTPUT_LENGTH';originalCounterReceipt='NOT_WRITTEN';
        responses=$null;protocol=$null;additionalPackageNetworkReads=0;fullTransferAttempts=1}
      Save-Json $result $proof
    }
    $receipt.ossSetupQualification=$result
    Complete-Checkpoint 'oss-setup-qualified'
  } finally {$lease.Dispose()}
}
function Read-RunCheckpoint([string]$Path) {
  $last=$null
  foreach($line in [IO.File]::ReadLines($Path)) {
    if(!$line.Trim()){continue}
    if($line -notmatch '"type"\s*:\s*"checkpoint"\s*[,}]'){continue}
    try {$entry=$line | ConvertFrom-Json -ErrorAction Stop}
    catch {Write-Warning 'Ignoring an incomplete or malformed run-log record; saved artifacts will still be verified.';continue}
    if($entry.PSObject.Properties['type'] -and $entry.type -eq 'checkpoint') {$last=$entry}
  }
  return $last
}
function Assert-SignedResumeContract($Saved) {
  $old=[string]$Saved.receipt.tooling.toolingCommit
  if($old -cnotmatch '^[a-f0-9]{40}$' -or $Saved.receipt.tooling.applicationCommit -cne $SourceCommit){throw 'Signed checkpoint source/tooling authority missing.'}
  foreach($relative in @('scripts/deploy-ecs.ps1','scripts/deploy-ecs-channel1.ps1')){
    $baseline=(& git.exe -C $Repository show "${old}:$relative") -join "`n"
    if($LASTEXITCODE -ne 0){throw 'Original publishing source unavailable.'}
    $current=[IO.File]::ReadAllText((Join-Path $Repository $relative)).Replace("`r`n","`n").TrimEnd()
    if($relative -like '*channel1.ps1'){
      if($baseline.TrimEnd() -cne $current){throw 'Critical Channel 1 publishing contract changed; signed resume STOP.'}
    } else {
      $errors=$null;$tokens=$null
      $a=[Management.Automation.Language.Parser]::ParseInput($baseline,[ref]$tokens,[ref]$errors)
      if($errors){throw 'Original operator parse failed.'}
      $b=[Management.Automation.Language.Parser]::ParseInput($current,[ref]$tokens,[ref]$errors)
      if($errors){throw 'Current operator parse failed.'}
      $new=@{};foreach($f in $b.FindAll({param($x) $x -is [Management.Automation.Language.FunctionDefinitionAst]},$true)){$new[$f.Name]=$f.Extent.Text}
      foreach($f in $a.FindAll({param($x) $x -is [Management.Automation.Language.FunctionDefinitionAst]},$true)){
        if(!$new.ContainsKey($f.Name) -or $new[$f.Name] -cne $f.Extent.Text){throw "Critical operator function changed: $($f.Name); signed resume STOP."}
      }
    }
  }
  $check=@'
import ast, pathlib, subprocess, sys
root, old = sys.argv[1:]
for relative in ('scripts/releases/channel1.py', 'hermes_cli/release_channels.py'):
    before=subprocess.check_output(['git.exe','-C',root,'show',old+':'+relative]).decode().replace('\r\n','\n')
    after=(pathlib.Path(root)/relative).read_text()
    if relative.startswith('hermes_cli'):
        if before != after: raise ValueError('Critical channel protocol changed')
    else:
        def globals(body):
            return [ast.dump(n, include_attributes=False) for n in ast.parse(body).body if not isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and not (isinstance(n,ast.If) and ast.unparse(n.test) == "__name__ == '__main__'")]
        if globals(before) != globals(after): raise ValueError('Critical publisher constants/imports changed')
        def functions(body):
            return {n.name: ast.dump(n, include_attributes=False) for n in ast.parse(body).body if isinstance(n,(ast.FunctionDef, ast.AsyncFunctionDef)) and n.name != 'main'}
        current=functions(after)
        if any(current.get(k)!=v for k,v in functions(before).items()):
            raise ValueError('Critical immutable publisher changed')
print('SIGNED_RESUME_CONTRACT_PASS')
'@
  $answer=$check | & $BuildPython - $Repository $old
  if($LASTEXITCODE -ne 0 -or $answer -cne 'SIGNED_RESUME_CONTRACT_PASS'){throw 'Critical signed-resume publishing contract mismatch.'}
}
function Restore-SignedRelease {
  if(!$BuildPython){
    $lock=Get-Content -LiteralPath (Join-Path $Repository 'pm/lock.json') -Raw | ConvertFrom-Json
    $script:BuildPython=Join-Path $BuildCache ('tools\python-'+$lock.packages.python.version+'-win32-x64\python.exe')
  }
  $saved=Read-RunCheckpoint (Get-DeploymentPath $Output 'checkpoints.jsonl')
  if(!$saved -or !$saved.completed.PSObject.Properties['signed']){throw 'No retained signed checkpoint; resume STOP, never rebuild.'}
  $binding=$saved.binding | ConvertFrom-Json
  if($binding.mode -cne 'Prod' -or !$binding.skipLocalInstall -or !$binding.nativePublishOnly -or
     $binding.setupContract -cne 'cloud-channel-oss-native-v3' -or $binding.channelContract -cne 'current-only-channel-metadata-v1' -or
     !$binding.PSObject.Properties['ossSetupQualification'] -or !$binding.ossSetupQualification -or
     !$binding.PSObject.Properties['ossRuntimeRoot'] -or !$binding.PSObject.Properties['ossWslDistro']){
    throw 'Unsupported signed checkpoint publication contract.'
  }
  $map=@{ExpectedInputSha256='inputSha256';SourceCommit='source';Version='version';BuildId='build';Thumbprint='signer';
    SshTarget='target';RemoteRoot='root';PublicBase='origin';UserProfile='profile';NativeUpdateFrom='nativeUpdateFrom';
    ExpectedVersion='expectedVersion';ExpectedChannelSha256='expectedChannelSha256';NativeUserData='nativeUserData';
    RecoveryMsix='recoveryMsix';ProfileSampleManifest='profileSampleManifest';CriticalFileManifest='criticalFileManifest';
    OssRuntimeRoot='ossRuntimeRoot';OssWslDistro='ossWslDistro';OssSetupQualification='ossSetupQualification'}
  foreach($key in $map.Keys){Set-Variable -Scope Script -Name $key -Value $binding.($map[$key]) -WhatIf:$false}
  if($binding.PSObject.Properties['channelRecoveryMsix']){$script:ChannelRecoveryMsix=[string]$binding.channelRecoveryMsix}
  $script:SkipLocalInstall=$true;$script:NativePublishOnly=$true
  $script:Msix=Get-DeploymentPath $Output 'SemantierAgent.msix'
  if((Hash $script:Msix) -cne $saved.receipt.sha256){throw 'Retained signed MSIX changed; resume STOP.'}
  $script:resumeInputSha256=$saved.receipt.sha256
  Assert-SignedResumeContract $saved
}
function ConvertTo-ReleasePayload([byte[]]$Bytes) {
  $stream=[IO.MemoryStream]::new()
  $gzip=[IO.Compression.GZipStream]::new($stream,[IO.Compression.CompressionLevel]::SmallestSize,$true)
  $gzip.Write($Bytes,0,$Bytes.Length);$gzip.Dispose()
  $encoded=[Convert]::ToBase64String($stream.ToArray());$stream.Dispose()
  return $encoded
}
function Invoke-RollbackRetirement {
  if($RetireRollbackBuild -cnotmatch '^(?:[a-f0-9]{32}|(?:0|[1-9][0-9]{0,4})(?:\.(?:0|[1-9][0-9]{0,4})){3})$' -or $RetireRollbackSha256 -cnotmatch '^[a-f0-9]{64}$' -or
     $ExpectedChannelSha256 -cnotmatch '^[a-f0-9]{64}$' -or $BuildMode -cne 'Prod' -or
     $Latest -or $Commit -or $ResumeSigned -or $NewRun -or $BuildOnly -or $SetupOnly -or $LocalOnly -or $NativeUpdateFrom){
    throw 'Rollback retirement requires explicit Prod, immutable build/package/pointer hashes, and no build/publish/install modes.'
  }
  $plan=@{operation='RETIRE_OBSOLETE_ROLLBACK';buildId=$RetireRollbackBuild;sha256=$RetireRollbackSha256;expectedChannelSha256=$ExpectedChannelSha256;root=$RemoteRoot;localInstallation='UNCHANGED';llmCalls=0}
  if($WhatIfPreference){$plan | ConvertTo-Json -Compress;return}
  Initialize-ReleasePaths
  if(!$script:RuntimeRoot -or $script:SourceBinding.hermesGitlink -cne $script:SourceBinding.toolingHermesHead){throw 'Retirement tooling must equal the committed Runtime gitlink.'}
  $dirty=& git.exe -C $Repository status --porcelain
  if($LASTEXITCODE -ne 0 -or $dirty){throw 'Retirement tooling must be committed and clean.'}
  if($RemoteRoot -cnotmatch '^/opt/[A-Za-z0-9_/-]+/releases$' -or $RemoteRoot.Contains('/../') -or
     $SshTarget -cnotmatch '^[A-Za-z0-9_.-]+@[A-Za-z0-9.-]+$'){throw 'Invalid retirement destination.'}
  $receiptPath=Get-DeploymentPath $Output 'result.json'
  if(!(Test-Path -LiteralPath $receiptPath)){throw 'Select the existing release receipt directory.'}
  $script:sshOptions=Get-EcsSshOptions
  $publisher=ConvertTo-ReleasePayload ([IO.File]::ReadAllBytes((Join-Path $PSScriptRoot 'releases/channel1.py')))
  $retirementProtocol=ConvertTo-ReleasePayload ([IO.File]::ReadAllBytes((Join-Path $Repository 'hermes_cli/release_channels.py')))
  $arguments=@{root=$RemoteRoot;build_id=$RetireRollbackBuild;package_sha256=$RetireRollbackSha256;expected_previous_sha256=$ExpectedChannelSha256;apply=$true} | ConvertTo-Json -Compress
  $args64=[Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($arguments))
  $body="import base64,gzip,json,types,sys`np=types.ModuleType('channel1_protocol');sys.modules[p.__name__]=p;exec(gzip.decompress(base64.b64decode('$retirementProtocol')),p.__dict__)`nc=types.ModuleType('channel1');exec(gzip.decompress(base64.b64decode('$publisher')),c.__dict__)`nprint(json.dumps(c.retire_package(**json.loads(base64.b64decode('$args64')),protocol=p)))"
  $encoded=ConvertTo-ReleasePayload ([Text.Encoding]::UTF8.GetBytes($body))
  if($encoded.Length -gt 2097152){throw 'Retirement source payload exceeds its bounded stdin limit.'}
  $failed=$false
  try {
    $result=Ssh "python3 -c 'import base64,gzip,sys;exec(gzip.decompress(base64.b64decode(sys.stdin.read())))'" -InputText $encoded
    $result=$result | ConvertFrom-Json
  } catch {
    $failed=$true
    $result=[pscustomobject]@{result='STOP';buildId=$RetireRollbackBuild;error=$_.Exception.Message;reclaimedBytes=0}
  }
  $saved=Get-Content -LiteralPath $receiptPath -Raw | ConvertFrom-Json
  $saved | Add-Member -NotePropertyName rollbackRetirement -NotePropertyValue $result -Force
  Save-Json $saved $receiptPath
  $script:statusLog=Get-DeploymentPath $Output 'checkpoints.jsonl'
  Write-RunEvent @{type='rollback-retirement';at=[DateTime]::UtcNow.ToString('o');result=$result;tooling=$script:SourceBinding}
  [IO.File]::AppendAllText((Get-DeploymentPath $Output 'release-note.md'),"`nRollback retirement: $($result.result); build: $RetireRollbackBuild; bytes reclaimed: $($result.reclaimedBytes). Local signed files untouched; remote checks and outcome are recorded in the receipt.`n",$utf8)
  $result | ConvertTo-Json -Depth 10 -Compress
  if($failed){throw 'Rollback retirement STOP; see existing receipt.rollbackRetirement.'}
}
function Get-EcsCapacitySources {
  # A valid Git pin does not prove actual sparse-checkout contents.
  $sources=[ordered]@{cloud=(Join-Path (Split-Path -Parent $Repository) 'deploy/ecs-cloud/operations.py');publisher=(Join-Path $PSScriptRoot 'releases/channel1.py')}
  foreach($path in $sources.Values){
    if(!(Test-Path -LiteralPath $path -PathType Leaf)){throw "Required publication helper missing from selected checkout: $path"}
    $stream=[IO.File]::OpenRead($path)
    try {if($stream.Length -eq 0){throw "Required publication helper is empty: $path"}} finally {$stream.Dispose()}
  }
  return $sources
}
function Get-EcsCapacityRecovery([string]$Stage,[long]$Size) {
  $sources=Get-EcsCapacitySources
  # Explicit retirement is a separate operation; omit its unused functions from
  # this bounded Windows SSH payload, retaining the existing publisher verbatim.
  $source=[IO.File]::ReadAllText($sources.publisher).Replace("`r`n","`n")
  $retirementStart=$source.IndexOf("`ndef _assert_package_inactive(")
  $mainStart=$source.IndexOf("`ndef main():",$retirementStart)
  if($retirementStart -lt 0 -or $mainStart -le $retirementStart){throw 'Publisher retirement source boundary missing.'}
  $source=$source.Remove($retirementStart,$mainStart-$retirementStart)
  $publisher=ConvertTo-ReleasePayload ([Text.Encoding]::UTF8.GetBytes($source))
  $operations=ConvertTo-ReleasePayload ([IO.File]::ReadAllBytes($sources.cloud))
  $argsJson=@{root=$RemoteRoot;stage=$Stage;size=$Size;expected=$ExpectedChannelSha256} | ConvertTo-Json -Compress
  $args64=[Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($argsJson))
  $body=@'
import base64,gzip,json,os,pathlib,stat,types
c=types.ModuleType('channel1');exec(gzip.decompress(base64.b64decode('__PUBLISHER__')),c.__dict__)
o=types.ModuleType('operations');exec(gzip.decompress(base64.b64decode('__OPERATIONS__')),o.__dict__)
a=json.loads(base64.b64decode('__ARGS__'));root=pathlib.Path(a['root']);stage=pathlib.Path(a['stage'])
if stage.parent!=root.parent or stage.is_symlink(): raise ValueError('Invalid upload owner')
remaining=a['size']
if stage.exists():
    info=stage.stat()
    if not stat.S_ISDIR(info.st_mode) or stat.S_IMODE(info.st_mode)!=0o700 or info.st_uid!=os.getuid():
        raise ValueError('Ambiguous upload directory owner')
    package=stage/'SemantierAgent.msix'
    if package.exists():
        p=package.lstat()
        if not stat.S_ISREG(p.st_mode) or p.st_nlink!=1 or p.st_uid!=os.getuid() or p.st_size>a['size']:
            raise ValueError('Ambiguous partial upload')
        remaining-=p.st_size
report=c.recover_space(root,expected_previous_sha256=a['expected'],required_bytes=remaining+67108864,protected_stage=stage,
                      reference_roots=['/opt/semantier-cloud-live-v1/landing-cn'],
                      retire_images=lambda:o.retire_release_images('/opt/semantier-cloud-live-v1'))
if report['result']=='CAPACITY_READY': stage.mkdir(mode=0o700,exist_ok=True)
print(json.dumps(report))
'@
  $body=$body.Replace('__PUBLISHER__',$publisher).Replace('__OPERATIONS__',$operations).Replace('__ARGS__',$args64)
  $encoded=ConvertTo-ReleasePayload ([Text.Encoding]::UTF8.GetBytes($body))
  if($encoded.Length -gt 2097152){throw 'Capacity source payload exceeds its bounded stdin limit.'}
  $json=Ssh "python3 -c 'import base64,gzip,sys;exec(gzip.decompress(base64.b64decode(sys.stdin.read())))'" -InputText $encoded
  return ($json | ConvertFrom-Json -AsHashtable)
}
function Get-ExpiredEcsUploadCleanup([string]$Root, [string]$CurrentStage) {
  if($Root -cnotmatch '^/[A-Za-z0-9_./-]+$' -or $Root.Contains('/../') -or
     $CurrentStage -cnotmatch ('^'+[Regex]::Escape($Root)+'/\.semantier-stage-[a-f0-9]{32}$')) {
    throw 'Invalid ECS upload cleanup scope.'
  }
  # Only unpublished, inactive uploads older than 24h. Live MSIX/Setup/catalog
  # retirement remains under the existing verified-Landing cleanup below.
  $command=@'
flock -n '__ROOT__/.channel1-publication.lock' python3 - '__ROOT__' '__CURRENT__' <<'PY'
import json,os,re,stat,sys,time
from pathlib import Path
root,current=map(Path,sys.argv[1:])
if root.is_symlink() or root.resolve()!=root:
    raise RuntimeError('Upload root must be a real canonical directory')
cutoff=time.time()-86400
removed=[]
reclaimed=0
for stage in sorted(root.iterdir()):
    if stage==current or not re.fullmatch(r'\.semantier-stage-[a-f0-9]{32}',stage.name):
        continue
    meta=stage.lstat()
    if not stat.S_ISDIR(meta.st_mode) or stat.S_IMODE(meta.st_mode)&0o077:
        continue
    entries=list(stage.iterdir())
    if not entries or any(p.name not in {'SemantierAgent.msix','SemantierAgent.msix.sha256'} for p in entries):
        continue
    snapshots={p:p.lstat() for p in entries}
    if any(not stat.S_ISREG(s.st_mode) or s.st_uid!=meta.st_uid or s.st_mtime>=cutoff for s in snapshots.values()):
        continue
    active=False
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            if proc.stat().st_uid!=meta.st_uid:
                continue
            for fd in (proc/'fd').iterdir():
                try:
                    if Path(os.readlink(fd)) in snapshots:
                        active=True
                except FileNotFoundError:
                    pass
        except (FileNotFoundError,ProcessLookupError):
            pass
    def unchanged(a,b):
        fields=('st_ino','st_dev','st_mode','st_uid','st_size','st_mtime_ns','st_ctime_ns')
        return all(getattr(a,k)==getattr(b,k) for k in fields)
    if active or not unchanged(stage.lstat(),meta) or any(not unchanged(p.lstat(),s) for p,s in snapshots.items()):
        continue
    for p,s in snapshots.items():
        p.unlink()
        reclaimed+=s.st_size
    stage.rmdir()
    removed.append(str(stage))
print(json.dumps({'result':'EXPIRED_UPLOAD_CLEANUP_PASS','removed':removed,'bytes':reclaimed}))
PY
'@
  return $command.Replace('__ROOT__',$Root).Replace('__CURRENT__',$CurrentStage)
}
function Save-Json($Value, [string]$Path) {
  $temporary=$Path+'.tmp'
  [IO.File]::WriteAllText($temporary, (ConvertTo-Json -InputObject $Value -Depth 32), $utf8)
  if ([IO.File]::Exists($Path)) {[IO.File]::Replace($temporary,$Path,$Path+'.previous')} else {[IO.File]::Move($temporary,$Path)}
}
function Start-DeploymentTimer {
  return @{startedAt=[DateTime]::UtcNow.ToString('o');clock=[Diagnostics.Stopwatch]::StartNew()}
}
function Stop-DeploymentTimer($Timer) {
  $Timer.clock.Stop()
  return @{startedAt=$Timer.startedAt;seconds=[math]::Round($Timer.clock.Elapsed.TotalSeconds,3)}
}
function Complete-Checkpoint([string]$Stage,[hashtable]$Operation) {
  # A checkpoint interval can include earlier build work or a resumed check.
  # Only time the concrete operation when this invocation executed it.
  $seconds=[math]::Round($script:milestoneClock.Elapsed.TotalSeconds,3)
  $timing=@{type='milestone-timing';stage=$Stage;seconds=$seconds;mode=$BuildMode;at=[DateTime]::UtcNow.ToString('o')}
  if($Operation){$timing.operation=$Operation}
  Write-RunEvent $timing
  Report-Status ("Milestone {0}: {1:N3}s since previous checkpoint" -f $Stage,$seconds)
  $script:milestoneClock.Restart()
  Save-Json $receipt (Get-DeploymentPath $Output 'result.json')
  $script:checkpoints[$Stage]=[DateTime]::UtcNow.ToString('o')
  Write-RunEvent @{type='checkpoint';stage=$Stage;status='SUCCESS';at=$script:checkpoints[$Stage];
    binding=$script:runBinding;completed=$script:checkpoints;receipt=$receipt}
  Report-Status "Checkpoint saved: $Stage"
}
function Test-UnsignedRepackageResume($Saved, [string]$Binding, $Build) {
  if(!$Build -or $Build.stage -cne 'built' -or @($Saved.completed.PSObject.Properties).Count){return $false}
  try{$old=$Saved.binding | ConvertFrom-Json;$current=$Binding | ConvertFrom-Json}catch{return $false}
  $oldNames=@($old.PSObject.Properties.Name | Sort-Object)
  $newNames=@($current.PSObject.Properties.Name | Sort-Object)
  if(($oldNames -join '|') -cne ($newNames -join '|')){return $false}
  foreach($name in $oldNames){
    if($name -cne 'inputSha256' -and $old.$name -cne $current.$name){return $false}
  }
  return ($old.inputSha256 -cne $current.inputSha256 -and $Build.commit -ceq $current.source -and
    ($Build.version+'.0') -ceq $current.version -and $Build.sha256 -ceq $current.inputSha256)
}
function Run([string]$Exe, [string[]]$Arguments) {
  $timer = [Diagnostics.Stopwatch]::StartNew()
  Report-Status (("Running {0} {1}" -f [IO.Path]::GetFileName($Exe), ($Arguments -join ' ')).TrimEnd())
  if([IO.Path]::GetFileName($Exe) -ieq 'sftp.exe') {
    # The progress meter needs the inherited console, not a PowerShell pipe.
    & $Exe @Arguments
  } elseif([IO.Path]::GetFileName($Exe) -ieq 'ssh.exe') {
    & $Exe @Arguments | Out-Host
  } elseif([IO.Path]::GetFileName($Exe) -in @('python.exe','python3.exe')) {
    # Windows PowerShell represents native stderr as ErrorRecord objects.
    # Keep draining both streams so the actual builder error reaches the run log.
    $previousErrorPreference=$ErrorActionPreference
    try {
      $ErrorActionPreference='Continue'
      & $Exe @Arguments 2>&1 | ForEach-Object {
        $line=[string]$_
        Write-Host $line
        if($script:statusLog){Write-RunEvent @{type='output';at=[DateTime]::UtcNow.ToString('o');tool=[IO.Path]::GetFileName($Exe);message=$line}}
      }
      $nativeExit=$LASTEXITCODE
    } finally {$ErrorActionPreference=$previousErrorPreference}
    if($script:statusLog){Write-RunEvent @{type='milestone-timing';stage=($Arguments -join ' ');tool=[IO.Path]::GetFileName($Exe);seconds=[math]::Round($timer.Elapsed.TotalSeconds,3);status=$(if($nativeExit -eq 0){'SUCCESS'}else{'FAIL'});mode=$BuildMode}}
    if($nativeExit -ne 0){throw "$Exe failed with exit code $nativeExit; see builder output in $script:statusLog"}
    Report-Status ("Completed {0} ({1:0}s)" -f [IO.Path]::GetFileName($Exe), $timer.Elapsed.TotalSeconds)
    return
  } else { & $Exe @Arguments | Out-Host }
  if ($LASTEXITCODE -ne 0) { throw "$Exe failed with exit code $LASTEXITCODE" }
  Report-Status ("Completed {0} ({1:0}s)" -f [IO.Path]::GetFileName($Exe), $timer.Elapsed.TotalSeconds)
}
function Run-Setup([string]$Exe, [string[]]$Arguments) {
  Report-Status ("Setup: {0}; waiting for completion" -f $Arguments[0])
  # GUI-subsystem EXEs can otherwise return control to Windows PowerShell before
  # the command finishes. Pass a quoted command line and explicitly wait.
  $argsLine=($Arguments | ForEach-Object { '"' + $_.Replace('"','') + '"' }) -join ' '
  $p=Start-Process -FilePath $Exe -ArgumentList $argsLine -Wait -PassThru
  if ($p.ExitCode -ne 0) {throw "Setup command failed with exit code $($p.ExitCode): $Exe $($Arguments[0])"}
  Report-Status ("Setup completed: {0}" -f $Arguments[0])
}
function Hash([string]$Path) { (Get-FileHash -LiteralPath $Path -Algorithm SHA256 -ErrorAction Stop).Hash.ToLowerInvariant() }
function Read-ProfileBackup([string]$Backup) {
  # Direct assignment avoids nesting the JSON array in Windows PowerShell 5.1.
  $profileFiles=ConvertFrom-Json -InputObject ([IO.File]::ReadAllText((Get-DeploymentPath $Output 'profile-files.json')))
  foreach($file in $profileFiles){
    if($file.relative -isnot [string]){throw 'Invalid profile inventory entry: expected a single relative path.'}
    $target=$Backup+'\'+$file.relative
    if($LocalProfileBackup -and ($file.relative -match '[:/]|[. ](?:\\|$)' -or [IO.Path]::GetFullPath($target) -cne $target)){
      throw 'Invalid relative path in profile inventory.'
    }
    if(!(Test-Path -LiteralPath $target -PathType Leaf)){throw 'Checkpoint profile backup file missing.'}
    if($LocalProfileBackup -and (Get-Item -LiteralPath $target -Force).LinkType){throw 'Linked profile backup file refused.'}
  }
  return $profileFiles
}
function Save-ProfileBackup([string]$Backup) {
  if($LocalProfileBackup){Assert-LocalProfileSource}
  $profileFiles=@()
  if (Test-Path -LiteralPath $UserProfile) {
    $profilePath=(Resolve-Path -LiteralPath $UserProfile).Path.TrimEnd('\')
    # Runtime coordination files are regenerated, not persistent user state.
    $runtimeFiles=@('gateway.lock','gateway.pid','gateway_state.json','cron.pid','processes.json')
    Report-Status 'Backing up profile files, excluding transient gateway/PID state; no per-file hashing.'
    $databasePatterns=@('*.db','*.db-wal','*.db-shm','*.db-journal','*.sqlite','*.sqlite-*','*.sqlite3','*.sqlite3-*')
    & robocopy.exe $profilePath $backup /E /XJ /R:1 /W:1 /NFL /NDL /NP /XF @runtimeFiles @databasePatterns | Out-Host
    if ($LASTEXITCODE -gt 7) {
      Report-Status 'Checking for browser processes holding files in the selected profile.'
      if((Stop-ProfileBrowserHolders $profilePath) -gt 0) {
        & robocopy.exe $profilePath $backup /E /XJ /R:1 /W:1 /NFL /NDL /NP /XF @runtimeFiles @databasePatterns | Out-Host
      }
      if($LASTEXITCODE -gt 7) { throw "Profile backup failed (robocopy exit $LASTEXITCODE). Close any remaining file holders and retry." }
    }
    Report-Status 'Taking consistent SQLite snapshots, including committed WAL data; live databases are not byte-hashed.'
    Preserve-Databases 'backup'
    $profileFiles=@(Get-ChildItem -LiteralPath $profilePath -Recurse -Force:$LocalProfileBackup -File | Where-Object { $_.Name -notin $runtimeFiles -and $_.Name -notmatch '\.(db|sqlite|sqlite3)(-wal|-shm|-journal)?$' } | ForEach-Object {
      $relative=$_.FullName.Substring($profilePath.Length+1)
      if (!(Test-Path -LiteralPath (Join-Path $backup $relative) -PathType Leaf)) {throw "Profile backup file missing: $relative"}
      @{relative=$relative}
    })
    $profileFiles+=@(Get-ChildItem -LiteralPath $backup -Recurse -Force:$LocalProfileBackup -File | Where-Object { $_.Extension -in @('.db','.sqlite','.sqlite3') } | ForEach-Object {
      @{relative=$_.FullName.Substring($backup.Length+1)}
    })
  }
  Save-Json @($profileFiles) (Get-DeploymentPath $Output 'profile-files.json')
  if($LocalProfileBackup){$receipt.profileInventorySha256=Hash (Get-DeploymentPath $Output 'profile-files.json')}
  Complete-Checkpoint 'backup'
  return $profileFiles
}
function Preserve-Databases([string]$Mode) {
  if($LocalProfileBackup){Assert-LocalProfileSource}
  $python=$BuildPython
  $code=@'
import os,sqlite3,sys,time,uuid
from contextlib import closing
from pathlib import Path
mode,home,backup=sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3])
verify=sys.argv[4]=='Prod'
suffixes={'.db','.sqlite','.sqlite3'}
def connect(path,immutable=False):
    return sqlite3.connect(path.resolve().as_uri()+('?mode=ro&immutable=1' if immutable else '?mode=ro'),uri=True,timeout=5)
if mode=='backup':
    for source in home.rglob('*'):
        if not source.is_file() or source.suffix.lower() not in suffixes: continue
        target=backup/source.relative_to(home);target.parent.mkdir(parents=True,exist_ok=True)
        temporary=target.with_name(target.name+'.snapshot-'+uuid.uuid4().hex)
        deadline=time.monotonic()+60
        def progress(status,remaining,total):
            if time.monotonic()>deadline: raise TimeoutError('SQLite snapshot exceeded 60 seconds: '+str(source))
        try:
            with closing(connect(source)) as src,closing(sqlite3.connect(temporary)) as dst:
                src.backup(dst,pages=256,progress=progress,sleep=0.05)
                if verify and dst.execute('pragma integrity_check').fetchone()[0]!='ok': raise RuntimeError('Invalid SQLite snapshot: '+str(source))
            os.replace(temporary,target)
        finally:
            if temporary.exists(): temporary.unlink()
        print('SQLite snapshot verified: '+str(source.relative_to(home)))
else:
    for original in backup.rglob('*'):
        if not original.is_file() or original.suffix.lower() not in suffixes: continue
        current=home/original.relative_to(backup)
        with closing(connect(original,True)) as before,closing(connect(current)) as after:
            if after.execute('pragma integrity_check').fetchone()[0]!='ok': raise RuntimeError('Current database integrity failure: '+str(current))
            for (table,) in before.execute("select name from sqlite_master where type='table' and name in ('sessions','messages')"):
                columns={row[1] for row in before.execute('pragma table_info('+table+')')}
                if 'id' in columns:
                    old={row[0] for row in before.execute('select id from '+table)}
                    new={row[0] for row in after.execute('select id from '+table)}
                    if not old<=new: raise RuntimeError('Existing session/message IDs lost: '+str(current))
        print('SQLite data preserved: '+str(original.relative_to(backup)))
'@
  # Windows PowerShell 5.1 strips embedded quotes in native -c arguments.
  # Standard input preserves the source exactly, including SQL string literals.
  Report-Status ('SQLite '+$Mode+': running snapshot/preservation checks.')
  $code | & $python -B - $Mode $UserProfile $backup $BuildMode | Out-Host
  if($LASTEXITCODE -ne 0){throw "SQLite $Mode failed with exit code $LASTEXITCODE"}
}
function Test-PublicMsix([switch]$FullDownload) {
  $python=$BuildPython
  $code=@'
import hashlib,sys
from curl_cffi import requests,CurlHttpVersion,CurlOpt
url,wanted,size,mode=sys.argv[1:];size=int(size)
with requests.Session(trust_env=False,curl_options={CurlOpt.PROXY:b'',CurlOpt.SSL_OPTIONS:1<<4}) as client:
    options=dict(http_version=CurlHttpVersion.V3ONLY,allow_redirects=False,timeout=(15,60),headers={'Cache-Control':'no-cache','Accept-Encoding':'identity'})
    if mode=='head':
        response=client.head(url,**options)
        if response.status_code!=200 or int(response.headers.get('Content-Length','-1'))!=size:
            raise RuntimeError('Public H3 HEAD status/size mismatch')
        if response.headers.get('Accept-Ranges','').lower()!='bytes':
            raise RuntimeError('Public endpoint does not advertise byte-range support')
        print('PUBLIC_H3_HEAD_PASS: size='+str(size)+'; body download skipped')
    else:
        response=client.get(url,stream=True,**options)
        try:
            if response.status_code!=200: raise RuntimeError('Public H3 GET failed')
            digest=hashlib.sha256();total=0
            for chunk in response.iter_content():
                total+=len(chunk)
                if total>size: raise RuntimeError('Public package exceeds expected size')
                digest.update(chunk)
            if total!=size or digest.hexdigest()!=wanted: raise RuntimeError('Public package differs from local signed MSIX')
            print('PUBLIC_H3_FULL_SHA256_PASS')
        finally: response.close()
'@
  $mode=if($FullDownload){'full'}else{'head'}
  $code | & $python -B - "$PublicBase/releases/SemantierAgent.msix" $hash ([string](Get-Item -LiteralPath $signed).Length) $mode | Out-Host
  if($LASTEXITCODE -ne 0){throw "Public H3 $mode verification failed"}
}
function Require-Signature([string]$Path) {
  if($BuildMode -eq 'Beta'){return}
  Run $SignTool @('verify','/pa','/v',$Path)
  $signature = Get-AuthenticodeSignature -LiteralPath $Path
  if ($signature.Status -ne 'Valid' -or $signature.SignerCertificate.Thumbprint -cne $Thumbprint) {
    throw "Signature or signer mismatch: $Path"
  }
}
function Sign-Copy([string]$InputFile, [string]$Destination) {
  # Publisher equality is a signing prerequisite even when Beta tests are off.
  if([IO.Path]::GetExtension($InputFile) -ieq '.msix') {
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $package=[IO.Compression.ZipFile]::OpenRead($InputFile)
    try{[xml]$manifest=Read-ZipText $package 'AppxManifest.xml'}finally{$package.Dispose()}
    if($env:VITE_PROJECT_CONTINUITY_DEV -ceq '1' -and $ExpectedVersion){
      Run $BuildPython @((Join-Path $PSScriptRoot 'verify-projects-msix.py'),$InputFile,'--require-version',$ExpectedVersion,'--require-mount')
    }
    $cert=Get-Item -LiteralPath ('Cert:\CurrentUser\My\'+$Thumbprint)
    if($manifest.Package.Identity.Publisher -cne $cert.Subject){throw 'MSIX Publisher does not match signing certificate; resume -Commit to repackage with the configured publisher.'}
  }
  Copy-Item -LiteralPath $InputFile -Destination $Destination
  $signature = Get-AuthenticodeSignature -LiteralPath $Destination
  if ($signature.Status -eq 'NotSigned') {
    Run $SignTool @('sign','/fd','SHA256','/sha1',$Thumbprint,'/tr',$TimestampUrl,'/td','SHA256',$Destination)
  }
  Require-Signature $Destination
}
function Read-ZipText($Archive, [string]$Name) {
  $entry = $Archive.GetEntry($Name)
  if (!$entry -or $entry.Length -gt 4194304) { throw "Missing/oversized package entry: $Name" }
  $reader = New-Object IO.StreamReader($entry.Open())
  try { $reader.ReadToEnd() } finally { $reader.Dispose() }
}
function Ssh([string]$Command, [string]$InputText) {
  # Base64 avoids Windows/POSIX quoting differences, including $ and newlines.
  $encoded=[Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($Command.Replace("`r",'')))
  $previousErrorPreference=$ErrorActionPreference
  try {
    $ErrorActionPreference='Continue'
    if($PSBoundParameters.ContainsKey('InputText')){
      $text = @($InputText | & ssh.exe @sshOptions $SshTarget $Command 2>&1)
    }else{
      $text = @(& ssh.exe @sshOptions $SshTarget "printf '%s' '$encoded' | base64 -d | sh" 2>&1)
    }
    $remoteExit=$LASTEXITCODE
  } finally {$ErrorActionPreference=$previousErrorPreference}
  if ($remoteExit -ne 0) {
    $detail=($text | ForEach-Object {[string]$_}) -join "`n"
    if($script:statusLog){Write-RunEvent @{type='remote-error';exitCode=$remoteExit;message=$detail;at=[DateTime]::UtcNow.ToString('o')}}
    throw "ECS SSH command failed ($remoteExit): $detail"
  }
  return ($text -join "`n")
}
function Transfer-Sftp([string]$LocalFile, [string]$RemoteFile, [switch]$Download, [switch]$Overwrite) {
  if($LocalFile -match '[\r\n"]' -or $RemoteFile -match '[\r\n"]'){throw 'Invalid SFTP filename.'}
  if(!$Download) {
    # Windows OpenSSH reput requires the remote file to exist. Create only a
    # missing staging file; never truncate an existing resumable upload.
    if($RemoteFile -match "'"){throw 'Invalid remote SFTP filename.'}
    $null=Ssh "set -eu; if test ! -e '$RemoteFile'; then umask 077; : > '$RemoteFile'; fi; test -f '$RemoteFile'; test ! -L '$RemoteFile'"
  }
  $local=$LocalFile.Replace('\','/').Replace('[','\[').Replace(']','\]').Replace('*','\*').Replace('?','\?')
  $command=if($Download){'get "'+$RemoteFile+'" "'+$local+'"'}elseif($Overwrite){'put "'+$local+'" "'+$RemoteFile+'"'}else{'reput "'+$local+'" "'+$RemoteFile+'"'}
  # OpenSSH reads the batch from stdin and returns a failure for an unsuccessful transfer.
  $previousEncoding=$OutputEncoding
  try {
    $OutputEncoding=$utf8
    $command | & sftp.exe @sshOptions -N -b '-' $SshTarget
    if($LASTEXITCODE){throw "SFTP transfer failed ($LASTEXITCODE)"}
  } finally {$OutputEncoding=$previousEncoding}
}
function Upload([string]$Path, [string]$RemoteFile) {
  if($BuildMode -eq 'Beta'){Transfer-Sftp $Path $RemoteFile;Complete-Checkpoint ('upload-'+[IO.Path]::GetFileName($Path));return}
  if([IO.Path]::GetExtension($Path) -ieq '.exe') {
    Require-Signature $Path
    Report-Status ('Uploading signed Setup: '+[IO.Path]::GetFileName($Path))
    Transfer-Sftp $Path $RemoteFile
    Complete-Checkpoint ('upload-'+[IO.Path]::GetFileName($Path))
    return
  }
  $localHash=Hash $Path
  $remoteHash=Ssh "if test -f '$RemoteFile'; then sha256sum '$RemoteFile' | cut -d' ' -f1; fi"
  if($remoteHash -ceq $localHash) {Report-Status ('Reusing verified upload: '+[IO.Path]::GetFileName($Path));return}
  Report-Status ("Uploading {0} ({1:N1} MiB)" -f [IO.Path]::GetFileName($Path), ((Get-Item -LiteralPath $Path).Length / 1MB))
  # Changed control files have different prefixes; reput may only resume the
  # same immutable package bytes. Replace these small owned stage files whole.
  Transfer-Sftp $Path $RemoteFile -Overwrite:($NativeUpdateFrom -and [IO.Path]::GetExtension($Path) -in @('.py','.json'))
  $remoteHash=Ssh "sha256sum '$RemoteFile' | cut -d' ' -f1"
  if($remoteHash -cne $localHash){throw 'Uploaded file hash mismatch.'}
  Complete-Checkpoint ('upload-'+[IO.Path]::GetFileName($Path))
}
function Prepare-IndependentSetup {
  $setupName=if($LocalSetup){'semantier-setup-ch0.exe'}else{'semantier-setup-ch1.exe'}
  $setup=Get-DeploymentPath $Output $setupName
  $setupExpected=if($LocalSetup){'local-adjacent-single-msix'}else{"${PublicBase}/releases/channels/semantier-acceptance.json"}
  $setupContractVersion=$setupExpected+'|cloud-channel-oss-native-v3'
  if($UpdateSetup -and !$receipt.Contains('setupExplicitUpdate')){$script:checkpoints.Remove('setup')}
  if($script:checkpoints.ContainsKey('setup')) {
    Require-Signature $setup
    Report-Status 'Reusing checkpointed signed Setup.'
  } else {
  $setupExpected=if($LocalSetup){'local-adjacent-single-msix'}else{"${PublicBase}/releases/channels/semantier-acceptance.json"}
  $setupIsReusable=$false
  # Do not execute an older cached Setup merely to discover its command-line API.
  # Only our own prior fixed-file builds carry this separate contract marker.
  $cachedContract=$SetupExe+'.fixed-msix-url.txt'
  $setupContractVersion=$setupExpected+'|cloud-channel-oss-native-v3'
  if (!$UpdateSetup -and (Test-Path -LiteralPath $SetupExe -PathType Leaf) -and
      (Get-Item -LiteralPath $SetupExe).Length -le 2097152 -and
      (Test-Path -LiteralPath $cachedContract -PathType Leaf) -and
      (([IO.File]::ReadAllText($cachedContract)).Trim() -ceq ($setupContractVersion+'|asimov-v1'))) {
    try {
      Require-Signature $SetupExe
      $probe=Get-DeploymentPath $Output 'setup-contract.txt'
      Run-Setup $SetupExe @('--describe-fixed-download',$probe)
      if ((Test-Path -LiteralPath $probe -PathType Leaf) -and
          (([IO.File]::ReadAllText($probe)).Trim() -ceq $setupExpected)) {
        $setupIsReusable=$true
        Copy-Item -LiteralPath $SetupExe -Destination $setup
      }
    } catch { Write-Host 'Cached Setup does not support fixed-file contract; will build the small Setup only.' }
  }
  if (!$setupIsReusable) {
    Report-Status ('Building small '+$(if($LocalSetup){'offline'}else{'WinHTTP'})+' Setup with Windows .NET Framework; no runtime bundling.')
    $compiler=Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
    $setupWork=Get-DeploymentPath $Output 'setup-build'
    New-Item -ItemType Directory -Path $setupWork -Force | Out-Null
    $installerSource=Join-Path $Repository 'win-native-installer'
    $source=[IO.File]::ReadAllText((Join-Path $installerSource 'Program.cs'))+"`n"+
      [IO.File]::ReadAllText((Join-Path $installerSource 'ReleaseMetadata.cs'))+"`n"+
      [IO.File]::ReadAllText((Join-Path $installerSource 'WinHttp.cs'))+"`n"+
      [IO.File]::ReadAllText((Join-Path $installerSource 'InstallerWindow.cs'))
    [IO.File]::WriteAllText((Join-Path $setupWork 'Program.cs'),$source,$utf8)
    $manifestPath=Join-Path $setupWork 'setup.manifest'
    Copy-Item -LiteralPath (Join-Path $installerSource 'setup.manifest') -Destination $manifestPath
    $built=Join-Path $setupWork 'SemantierSetup.exe'
    $setupDefine=if($LocalSetup){'/define:LOCAL_SETUP'}else{'/define:ONLINE_SETUP'}
    Run $compiler @($setupDefine,'/nologo','/target:winexe','/platform:x64','/optimize+',
      ('/out:'+$built),('/win32manifest:'+$manifestPath),('/win32icon:'+(Join-Path $Repository 'apps\desktop\assets\icon.ico')),
      ('/resource:'+(Join-Path $Repository 'apps\desktop\assets\icon.ico')+',Semantier.icon.ico'),
      ('/resource:'+(Join-Path $installerSource 'SemantierPublisher.cer')+',Semantier.publisher.cer'),
      ('/resource:'+(Join-Path $Repository 'apps\desktop\assets\icon.png')+',Semantier.logo.png'),
      '/reference:System.Windows.Forms.dll','/reference:System.Drawing.dll',
      '/reference:System.Xml.Linq.dll','/reference:System.Runtime.Serialization.dll','/reference:System.IO.Compression.dll',
      '/reference:System.IO.Compression.FileSystem.dll',(Join-Path $setupWork 'Program.cs'))
    if((Get-Item -LiteralPath $built).Length -gt 2097152){throw 'Native Setup exceeds the 2 MiB size budget.'}
    Sign-Copy $built $setup
    New-Item -ItemType Directory -Path (Split-Path -Parent $SetupExe) -Force | Out-Null
    Copy-Item -LiteralPath $setup -Destination $SetupExe
    [IO.File]::WriteAllText($cachedContract,($setupContractVersion+'|asimov-v1'),$utf8)
  }
  Require-Signature $setup
  $probe=Get-DeploymentPath $Output 'setup-contract-verified.txt'
  Run-Setup $setup @('--describe-fixed-download',$probe)
  if (!(Test-Path -LiteralPath $probe -PathType Leaf) -or
      ([IO.File]::ReadAllText($probe)).Trim() -cne $setupExpected) {
    throw 'SETUP_PROTOCOL_INCOMPATIBLE: signed Setup does not target the one fixed ECS MSIX.'
  }
  $receipt.setupExe=$setup
  $receipt.setupBytes=(Get-Item -LiteralPath $setup).Length
  $receipt.setupImplementation=if($LocalSetup){'local-framework-asimov-v1'}else{'winhttp-framework-asimov-v2'}
  $receipt.fixedMsixUrl=$setupExpected
  Save-Json $receipt (Get-DeploymentPath $Output 'result.json')
  if($UpdateSetup){$receipt.setupExplicitUpdate=$true}
  Complete-Checkpoint 'setup'
  }
  return $setup
}
function Read-CommitBuild([string]$Path) {
  $last=$null
  if(Test-Path -LiteralPath $Path){
    foreach($line in [IO.File]::ReadLines($Path)){
      if(!$line.Trim()){continue}
        if($line -notmatch '"type"\s*:\s*"build"\s*[,}]'){continue}
      try{$entry=$line | ConvertFrom-Json -ErrorAction Stop}catch{continue}
      if($entry.PSObject.Properties['type'] -and $entry.type -eq 'build'){$last=$entry.build}
    }
  }
  return $last
}
function Remove-OlderDeploymentRuns([string]$KeepRun, [string]$CurrentVersion) {
  $root=[IO.Path]::GetFullPath('D:\repo\deliverables\work').TrimEnd('\')
  $keep=[IO.Path]::GetFullPath($KeepRun).TrimEnd('\')
  $current=[Version]$CurrentVersion
  $active=@(Get-CimInstance Win32_Process | Where-Object {$_.ExecutablePath} | ForEach-Object {$_.ExecutablePath})
  $removed=@();$deferred=@()
  foreach($directory in (Get-ChildItem -LiteralPath $root -Directory)){
    if(!(Test-DeploymentDirectoryName $directory.FullName)){continue}
    $path=[IO.Path]::GetFullPath($directory.FullName).TrimEnd('\')
    if($path -ieq $keep){continue}
    if([IO.Path]::GetDirectoryName($path) -ine $root){throw 'Deployment cleanup path escaped work root.'}
    if($directory.Attributes -band [IO.FileAttributes]::ReparsePoint){$deferred+=@($path);continue}
    $namedVersion=Get-ReleaseDirectoryVersion $path
    if($namedVersion -and $namedVersion -ge $current){continue}
    $log=Get-DeploymentPath $path 'checkpoints.jsonl'
    Assert-NoReparseAncestor $log
    $build=Read-CommitBuild $log
    $version=if($build){$v=[Version]$build.version;if($v.Revision -lt 0){[Version]($v.ToString()+'.0')}else{$v}}else{$null}
    $cancelled=$build -and $build.stage -eq 'cancelled'
    if(!$version -and (Test-Path -LiteralPath (Get-DeploymentPath $path 'result.json'))){
      $old=Get-Content -LiteralPath (Get-DeploymentPath $path 'result.json') -Raw | ConvertFrom-Json
      if($old.PSObject.Properties['plan'] -and $old.plan.PSObject.Properties['version']){$version=[Version]$old.plan.version}
    }
    if(!$cancelled -and (!$version -or $version -ge $current)){continue}
    $log=Get-DeploymentPath $path 'checkpoints.jsonl'
    $checkpoint=if(Test-Path -LiteralPath $log){Read-RunCheckpoint $log}else{$null}
    if(!$cancelled -and (!$checkpoint -or !$checkpoint.completed.PSObject.Properties['finished'])){continue}
    if(Test-Path -LiteralPath (Get-DeploymentPath $path 'source')){$deferred+=@($path);continue}
    if($namedVersion){
      if($version -ne $namedVersion -or (Test-Path -LiteralPath (Join-Path $path 'source-residue'))){
        $deferred+=@($path);continue
      }
      $packaging=Join-Path $path 'packaging'
      if(!(Test-Path -LiteralPath $packaging)){continue}
      $lock=Join-Path $path '.source.lock'
      $lease=$null
      try {
        Assert-NoReparseAncestor $packaging
        Assert-NoReparseAncestor $lock
        $lease=[IO.File]::Open($lock,'Open','ReadWrite','None')
        $owner=Read-SourceOwner $log
        if(!$owner -or $owner.kind -cne 'native-git-worktree-v1' -or $owner.run -ine $path -or
           $owner.source -ine (Join-Path $path 'source') -or $owner.commit -cne $build.commit){
          throw 'Missing or mismatched source ownership record.'
        }
        if(@($active | Where-Object {$_.StartsWith($path+'\',[StringComparison]::OrdinalIgnoreCase)}).Count){
          throw 'A process is using the release directory.'
        }
        Assert-StageInactive $owner
        $receiptPath=Get-DeploymentPath $path 'result.json'
        $signed=Get-DeploymentPath $path 'SemantierAgent.msix'
        Assert-NoReparseAncestor $receiptPath
        Assert-NoReparseAncestor $signed
        $receipt=Get-Content -LiteralPath $receiptPath -Raw | ConvertFrom-Json
        if($receipt.publicationVerification -cne 'PASS' -or $receipt.signedMsix -ine $signed -or
           $receipt.sha256 -cnotmatch '^[a-f0-9]{64}$' -or (Hash $signed) -cne $receipt.sha256){
          throw 'The retained signed product and publication receipt could not be verified.'
        }
        if(@(Get-ChildItem -LiteralPath $packaging -Force -Recurse | Where-Object {
          ($_.Attributes -band [IO.FileAttributes]::ReparsePoint) -or $_.Extension -ieq '.pfx'
        }).Count){throw 'Packaging contains a link or certificate.'}
        Remove-Item -LiteralPath $packaging -Recurse -Force -ErrorAction Stop
        $removed+=@($packaging)
      } catch {
        Report-Status ('Local packaging cleanup deferred: '+$path+'; '+$_.Exception.Message)
        $deferred+=@($path)
      } finally {if($lease){$lease.Dispose()}}
      continue
    }
    if(@(Get-ChildItem -LiteralPath $path -Recurse -File -Include '*.msix','*.exe','*.pfx').Count){$deferred+=@($path);continue}
    if(($directory.Attributes -band [IO.FileAttributes]::ReparsePoint) -or
      (Test-Path -LiteralPath (Get-DeploymentPath $path '.git')) -or
      @($active | Where-Object {$_.StartsWith($path+'\',[StringComparison]::OrdinalIgnoreCase)}).Count){
      $deferred+=@($path);continue
    }
    try{
      if(@(Get-ChildItem -LiteralPath $path -Recurse -Force | Where-Object {$_.Attributes -band [IO.FileAttributes]::ReparsePoint}).Count){
        $deferred+=@($path);continue
      }
      Report-Status ('Removing obsolete local deployment run, including its backups and artifacts: '+$path)
      Remove-Item -LiteralPath $path -Recurse -Force -ErrorAction Stop
      $removed+=@($path)
    }catch{Report-Status ('Local cleanup deferred: '+$path+'; '+$_.Exception.Message);$deferred+=@($path)}
  }
  return @{removed=$removed;deferred=$deferred}
}
function Initialize-RustPreflight {
  $rustRoot='D:\repo\deliverables\cache\rust\toolchain'
  $rustBin=Join-Path $rustRoot 'bin'
  if(!(Test-Path -LiteralPath (Join-Path $rustBin 'rustc.exe')) -or
     !(Test-Path -LiteralPath (Join-Path $rustBin 'cargo.exe')) -or
     !(Test-Path -LiteralPath (Join-Path $rustRoot 'lib\rustlib\x86_64-pc-windows-msvc\lib'))){
    $pattern='D:\repo\deliverables\work\ecs-deploy-*\desktop-job\home\AppData\Local\puccinialin\puccinialin\Cache\rustup\toolchains\stable-x86_64-pc-windows-msvc'
    $candidates=@(Get-Item -Path $pattern -ErrorAction SilentlyContinue | Where-Object {
      (Test-Path -LiteralPath (Join-Path $_.FullName 'bin\rustc.exe')) -and
      (Test-Path -LiteralPath (Join-Path $_.FullName 'bin\cargo.exe')) -and
      (Test-Path -LiteralPath (Join-Path $_.FullName 'lib\rustlib\x86_64-pc-windows-msvc\lib'))
    } | Sort-Object LastWriteTime -Descending)
    if(!$candidates.Count){throw 'No downloaded Windows x64 Rust toolchain available. Preflight will not install Rust automatically.'}
    Report-Status 'Preflight: copying the existing Rust toolchain to a fixed short cache path; no download.'
    New-Item -ItemType Directory -Path $rustRoot -Force | Out-Null
    & "$env:WINDIR\System32\robocopy.exe" $candidates[0].FullName $rustRoot /E /XJ /R:1 /W:1 /NFL /NDL /NP | Out-Host
    if($LASTEXITCODE -gt 7){throw 'Rust toolchain cache copy failed.'}
  }
  $cargoHome='D:\repo\deliverables\cache\cargo'
  New-Item -ItemType Directory -Path $cargoHome -Force | Out-Null
  $env:CARGO_HOME=$cargoHome
  $env:RUSTC=Join-Path $rustBin 'rustc.exe'
  $env:RUSTDOC=Join-Path $rustBin 'rustdoc.exe'
  $env:PATH=$rustBin+';'+$env:PATH
  $rustVersion=& $env:RUSTC -vV
  if($LASTEXITCODE -ne 0 -or !($rustVersion -contains 'host: x86_64-pc-windows-msvc')){throw 'Cached Rust compiler is invalid or not Windows x64 MSVC.'}
  $cargoVersion=& (Join-Path $rustBin 'cargo.exe') --version
  if($LASTEXITCODE -ne 0){throw 'Cached Cargo cannot start.'}
  $rustVersion | Out-Host;$cargoVersion | Out-Host
  Report-Status "Preflight: existing Rust ready; short Cargo cache: $cargoHome"
}
function Initialize-ElectronPreflight {
  if($Commit){
    $json=& git.exe -C $Repository show ($Commit+':apps/desktop/package.json')
    if($LASTEXITCODE -ne 0){throw 'Cannot read Electron version at requested commit.'}
    $package=($json -join "`n") | ConvertFrom-Json
  } else {$package=Get-Content -LiteralPath (Join-Path $Repository 'apps\desktop\package.json') -Raw | ConvertFrom-Json}
  $version=[string]$package.devDependencies.electron
  if($version -cnotmatch '^\d+\.\d+\.\d+$'){throw 'Electron version must be exactly pinned.'}
  $name="electron-v$version-win32-x64.zip"
  $base="https://github.com/electron/electron/releases/download/v$version"
  $cache=Join-Path $BuildCache 'packager\electron'
  New-Item -ItemType Directory -Path $cache -Force | Out-Null
  $zip=Join-Path $cache $name
  $sums=Join-Path $cache "SHASUMS256-v$version.txt"
  $pattern='(?m)^([a-fA-F0-9]{64})[ \t]+\*?'+[Regex]::Escape($name)+'\r?$'
  $legacy=Join-Path $cache 'SHASUMS256.txt'
  if(!(Test-Path -LiteralPath $sums) -and (Test-Path -LiteralPath $legacy)){
    if([Regex]::IsMatch([IO.File]::ReadAllText($legacy),$pattern)){Copy-Item -LiteralPath $legacy -Destination $sums}
  }
  if(!(Test-Path -LiteralPath $sums)){
    Report-Status "Preflight: downloading official Electron $version checksum list."
    Run 'curl.exe' @('--fail','--location','--retry','3','--retry-delay','2','--connect-timeout','15','--max-time','180',
      '--output',($sums+'.download'),"$base/SHASUMS256.txt")
    if(![Regex]::IsMatch([IO.File]::ReadAllText($sums+'.download'),$pattern)){throw 'Official Electron checksum entry missing.'}
    Move-Item -LiteralPath ($sums+'.download') -Destination $sums -Force
  }
  $match=[Regex]::Match([IO.File]::ReadAllText($sums),$pattern)
  if(!$match.Success){throw 'Cached Electron checksum list does not match requested version.'}
  $expected=$match.Groups[1].Value.ToLowerInvariant()
  if(!(Test-Path -LiteralPath $zip) -or (Hash $zip) -cne $expected){
    Report-Status "Preflight: downloading Electron $version; absent or invalid ZIP cache."
    Run 'curl.exe' @('--fail','--location','--retry','3','--retry-delay','2','--connect-timeout','15','--max-time','900',
      '--output',($zip+'.download'),"$base/$name")
    if((Hash ($zip+'.download')) -cne $expected){throw 'Electron archive failed official SHA-256 verification.'}
    Move-Item -LiteralPath ($zip+'.download') -Destination $zip -Force
  }
  $preload=Join-Path $cache "verified-electron-cache-v$version.mjs"
  $source=@'
import fs from 'node:fs';
import {Readable} from 'node:stream';
const files=new Map([[__SUM_URL__,__SUM_FILE__],[__ZIP_URL__,__ZIP_FILE__]]);
const original=globalThis.fetch;
globalThis.fetch=async(input,options)=>{
 const url=input instanceof Request?input.url:String(input),file=files.get(url);
 if(!file)return original(input,options);
 const method=options?.method||(input instanceof Request?input.method:'GET');
 if(method!=='GET'&&method!=='HEAD')return original(input,options);
 console.error('[VERIFIED LOCAL CACHE]',file);
 return new Response(method==='HEAD'?null:Readable.toWeb(fs.createReadStream(file)),{
  status:200,headers:{'content-length':String(fs.statSync(file).size),'content-type':file.endsWith('.zip')?'application/zip':'text/plain'}
 });
};
'@
  foreach($entry in @(@('__SUM_URL__',"$base/SHASUMS256.txt"),@('__SUM_FILE__',$sums),@('__ZIP_URL__',"$base/$name"),@('__ZIP_FILE__',$zip))){
    $source=$source.Replace($entry[0],(ConvertTo-Json -InputObject $entry[1] -Compress))
  }
  [IO.File]::WriteAllText($preload,$source,$utf8)
  Run $Node @('--check',$preload)
  $option='--import='+([Uri]$preload).AbsoluteUri
  $existing=[Environment]::GetEnvironmentVariable('NODE_OPTIONS','Process')
  if(!$existing -or !$existing.Contains($option)){$env:NODE_OPTIONS=($existing+' '+$option).Trim()}
  Write-RunEvent @{type='preflight-electron';at=[DateTime]::UtcNow.ToString('o');version=$version;sha256=$expected;status='PASS'}
  Report-Status "Preflight: Electron $version official SHA-256 verified; Node will reuse the local archive and checksums."
}
function Get-ValidatedNativeGit([string]$Executable='C:\Program Files\Git\cmd\git.exe') {
  if(!(Test-Path -LiteralPath $Executable -PathType Leaf)){
    throw "Canonical Git for Windows executable missing: $Executable. No installation attempted."
  }
  $PSNativeCommandUseErrorActionPreference=$false
  $version=@(& $Executable --version 2>&1)
  $exitCode=$LASTEXITCODE
  if($exitCode -ne 0 -or $version.Count -ne 1 -or [string]$version[0] -notmatch '^git version [0-9]+\.[0-9]+\.[0-9]+\.windows\.[0-9]+$'){
    throw "Git for Windows version validation failed: $Executable; exit=$exitCode. Diagnose the native loader before repairing the installation."
  }
  return $Executable
}
function Initialize-NativeBuildEnvironment([string]$Sdk='10.0.26100.0') {
  if([Environment]::OSVersion.Platform -ne [PlatformID]::Win32NT){throw 'Build preflight requires native Windows.'}
  $git=Get-ValidatedNativeGit
  $systemPaths=@($PSHOME,"$env:WINDIR\System32","$env:WINDIR","$env:WINDIR\System32\Wbem",
    "$env:WINDIR\System32\OpenSSH","$env:WINDIR\System32\WindowsPowerShell\v1.0",(Split-Path -Parent $git))
  $vs='C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\VsDevCmd.bat'
  if(!(Test-Path -LiteralPath $vs)){throw 'VS 2022 BuildTools is missing; preflight does not install tools.'}
  $command='set "PATH='+($systemPaths -join ';')+'" && call "'+$vs+'" -arch=x64 -host_arch=x64 -winsdk='+$sdk+' && set'
  $lines=& "$env:WINDIR\System32\cmd.exe" /d /s /c $command
  if($LASTEXITCODE -ne 0){
    $lines | Where-Object {$_ -match '^\[ERROR'} | Out-Host
    throw 'VS/SDK initialization failed. Build stopped before dependency preparation.'
  }
  foreach($line in $lines){
    $separator=$line.IndexOf('=');if($separator -le 0){continue}
    $name=$line.Substring(0,$separator)
    if($name -match '^(PATH|INCLUDE|LIB|LIBPATH|WindowsSDK.*|UniversalCRT.*|UCRTVersion|VCTools.*|VSINSTALLDIR|VCINSTALLDIR|VSCMD_ARG_.*)$'){
      Set-ReleaseEnvironment $name $line.Substring($separator+1)
    }
  }
  # VS can prepend its own tools; keep the canonical Git ahead of them.
  Set-ReleaseEnvironment 'PATH' ((Split-Path -Parent $git)+';'+$env:PATH)
  return (Get-ValidatedNativeGit)
}
function Initialize-BuildPreflight {
  param([switch]$NativeOnly)
  Report-Status 'Preflight: initializing Windows PATH and VS 2022 x64 SDK environment.'
  $sdk='10.0.26100.0'
  $null=Initialize-NativeBuildEnvironment -Sdk $sdk
  if(!$env:WindowsSdkDir){throw 'VS did not supply WindowsSdkDir.'}
  foreach($relative in @("Include\$sdk\um\winsdkver.h","Include\$sdk\shared\sdkddkver.h",
    "Include\$sdk\ucrt\stdio.h","Lib\$sdk\um\x64\gdi32.lib","Lib\$sdk\ucrt\x64\ucrt.lib")){
    $path=Join-Path $env:WindowsSdkDir $relative
    $stream=[IO.File]::Open($path,[IO.FileMode]::Open,[IO.FileAccess]::Read,[IO.FileShare]::ReadWrite)
    $stream.Dispose()
  }
  foreach($tool in @($BuildPython,$Node,$SignTool)){if(!(Test-Path -LiteralPath $tool -PathType Leaf)){throw "Required existing tool missing: $tool"}}
  $null=Get-Command git.exe,curl.exe,tar.exe -ErrorAction Stop
  # Fail before npm if MSBuild itself cannot recognize the selected SDK. This
  # target only checks SDK discovery; it does not compile or install anything.
  $probe=Get-DeploymentPath $Output 'sdk-preflight.vcxproj'
  $project=@'
<Project xmlns="http://schemas.microsoft.com/developer/msbuild/2003">
  <PropertyGroup><Configuration>Release</Configuration><Platform>x64</Platform><WindowsTargetPlatformVersion>10.0.26100.0</WindowsTargetPlatformVersion></PropertyGroup>
  <Import Project="$(VCTargetsPath)\Microsoft.Cpp.Default.props" />
  <PropertyGroup Label="Configuration"><ConfigurationType>Utility</ConfigurationType><PlatformToolset>v143</PlatformToolset></PropertyGroup>
  <Import Project="$(VCTargetsPath)\Microsoft.Cpp.props" />
  <Import Project="$(VCTargetsPath)\Microsoft.Cpp.targets" />
</Project>
'@
  [IO.File]::WriteAllText($probe,$project,$utf8)
  $msbuild=Join-Path $env:VSINSTALLDIR 'MSBuild\Current\Bin\MSBuild.exe'
  try {Run $msbuild @($probe,'/nologo','/v:minimal','/t:_CheckWindowsSDKInstalled')}
  catch {
    & $msbuild $probe /nologo /getProperty:WindowsSdkDir,WindowsSdkDir_10,TargetPlatformVersion,WindowsSDKInstalled | Out-Host
    throw 'Preflight failed: MSBuild cannot recognize the SDK despite VS initialization. No npm install or build was started.'
  }
  # Python wheels invoke link.exe directly, including its rc.exe/mt.exe children.
  # SDK file discovery alone does not prove that these tools are executable.
  $null=Get-Command cl.exe,link.exe,rc.exe,mt.exe -ErrorAction Stop
  $nativeProbe=Get-DeploymentPath $Output 'native-toolchain-preflight'
  New-Item -ItemType Directory -Path $nativeProbe -Force | Out-Null
  $probeC=Join-Path $nativeProbe 'probe.c'
  $probeObj=Join-Path $nativeProbe 'probe.obj'
  $probeExe=Join-Path $nativeProbe 'probe.exe'
  [IO.File]::WriteAllText($probeC,'int main(void) { return 0; }',[Text.Encoding]::ASCII)
  Run 'cl.exe' @('/nologo','/c',$probeC,('/Fo'+$probeObj))
  Run 'link.exe' @('/nologo','/MANIFEST:EMBED',('/OUT:'+$probeExe),$probeObj)
  Run $probeExe @()
  Report-Status 'Preflight: native compile, SDK resource/manifest linking and execution passed.'
  Initialize-RustPreflight
  if($NativeOnly){return}

  $cacheRoot='D:\repo\deliverables\cache\node-pre-gyp\get-windows'
  $archive=Join-Path $cacheRoot 'v9.3.0\napi-9-win32-unknown-x64.tar.gz'
  New-Item -ItemType Directory -Path (Split-Path -Parent $archive) -Force | Out-Null
  $valid=$false
  if((Test-Path -LiteralPath $archive) -and (Test-Path -LiteralPath ($archive+'.sha256'))){
    $valid=(Hash $archive) -ieq ([IO.File]::ReadAllText($archive+'.sha256')).Trim()
  }
  if(!$valid){
    Report-Status 'Preflight: downloading official get-windows 9.3.0 Windows x64 N-API 9 archive.'
    Run 'curl.exe' @('--fail','--location','--retry','3','--retry-delay','2','--connect-timeout','15','--max-time','180',
      '--output',($archive+'.download'),'https://github.com/sindresorhus/get-windows/releases/download/v9.3.0/napi-9-win32-unknown-x64.tar.gz')
    $entries=& tar.exe -tzf ($archive+'.download')
    if($LASTEXITCODE -ne 0 -or !($entries | Where-Object {$_ -match 'node-get-windows\.node$'})){throw 'Invalid official prebuilt archive.'}
    Move-Item -LiteralPath ($archive+'.download') -Destination $archive -Force
    [IO.File]::WriteAllText(($archive+'.sha256'),(Hash $archive),[Text.Encoding]::ASCII)
  }
  # node-pre-gyp 1.0.11 strips file:// instead of decoding a Windows file URL.
  # Its old url.resolve implementation therefore needs this readable local UNC.
  $mirror='file:////localhost/D$/repo/deliverables/cache/node-pre-gyp/get-windows/'
  $code=@'
const fs=require('node:fs'),url=require('node:url');
const path=url.resolve(url.resolve(process.argv[2],'v9.3.0/'),'napi-9-win32-unknown-x64.tar.gz').slice(7);
const fd=fs.openSync(path,'r');fs.closeSync(fd);console.log('Prebuilt cache readable through node-pre-gyp file path');
'@
  $code | & $Node - $mirror | Out-Host
  if($LASTEXITCODE -ne 0){throw 'Local prebuilt cache is not readable through localhost D$; no permissions were changed.'}
  [Environment]::SetEnvironmentVariable('npm_config_node_get-windows_binary_host_mirror',$mirror,'Process')
  Initialize-ElectronPreflight
  Write-RunEvent @{type='preflight';at=[DateTime]::UtcNow.ToString('o');status='PASS';sdk=$sdk;
    prebuiltArchive=$archive;prebuiltSha256=(Hash $archive)}
  Report-Status 'Build preflight PASS: Windows tools, VS/SDK, Rust, native prebuilt and verified Electron caches ready.'
}
function Install-LocalPilotPackage([string]$SignedPackage,$Volume) {
  $current=@(Get-AppxPackage -Name $identity)
  if($current.Count -gt 1 -or ($current.Count -eq 1 -and $current[0].Publisher -cne $publisher)){
    throw 'Local installation requires zero packages or one existing package with the verified publisher.'
  }
  if($current.Count -eq 1 -and [Version]$Version -le [Version]$current[0].Version){
    throw 'Local upgrade requires a newer version; downgrade and same-version replacement are forbidden.'
  }
  # Zero existing packages is the clean local-install case. Existing installs
  # retain the same in-place deployment and downgrade guards.
  Add-AppxPackage -Path $SignedPackage -Volume $Volume -ForceTargetApplicationShutdown
}
function Remove-ExistingAcceptancePackage {
  # Removing the bundle unregisters its main/resource packages for this user.
  # Do not remove other products, other users' installations, or profile files.
  $bundles=@(Get-AppxPackage -Name $identity -PackageTypeFilter Bundle)
  $packages=if($bundles.Count){$bundles}else{@(Get-AppxPackage -Name $identity)}
  foreach($package in $packages){
    Report-Status ('Uninstalling existing package: '+$package.PackageFullName)
    Remove-AppxPackage -Package $package.PackageFullName -ErrorAction Stop
  }
  if(@(Get-AppxPackage -Name $identity).Count -or @(Get-AppxPackage -Name $identity -PackageTypeFilter Bundle).Count){
    throw 'Existing acceptance package remains registered; installation stopped.'
  }
}
function Build-DesktopCheck {
  if($Commit -cnotmatch '^[a-f0-9]{40}$'){throw '-DesktopOnly requires an exact -Commit.'}
  if($WhatIfPreference){
    [ordered]@{result='DESKTOP_CHECK_PLAN';commit=$Commit;source=$BuildSource;output=$Output;
      compiler='existing scripts/build/desktop.mjs';nativeRuntime='separate full-build qualification';
      signing='NOT_RUN';installation='NOT_RUN';publication='NOT_RUN'} | ConvertTo-Json
    return
  }
  Initialize-LocalBuildSource $BuildSource $Commit
  Initialize-BuildPreflight -NativeOnly
  $desktopPrepared=Get-DeploymentPath $Output 'desktop-check-job\prepared.json'
  # Rebuild job-local bindings on every Desktop check; PM owns cache validation.
  Run $BuildPython @('-B',(Join-Path $BuildSource 'scripts\bundles\desktop.py'),'--repo',$BuildSource,
    '--commit',$Commit,'--variant','light','--prepare-only','--work',(Split-Path -Parent $desktopPrepared),'--cache',$BuildCache)
  $receipt=Join-Path $BuildSource 'node_modules\.hermes-node-deps.native-toolchain'
  if(!(Test-Path -LiteralPath $receipt)){throw 'Desktop dependencies are not prepared; use the existing preparation workflow first.'}
  $nativeIdentity=([IO.File]::ReadAllLines($receipt) | Select-Object -Last 1) | ConvertFrom-Json
  if($nativeIdentity -isnot [string] -or $nativeIdentity -cnotmatch '^[a-f0-9]{32}$'){throw 'Unsupported native-input receipt; no fallback attempted.'}
  $nativeInputs=Join-Path $BuildCache ('native\node\'+$nativeIdentity)
  if(!(Test-Path -LiteralPath $nativeInputs -PathType Container)){throw 'Prepared native Desktop inputs are unavailable.'}
  Initialize-DeploymentDirectory $Output
  $script:statusLog=Get-DeploymentPath $Output 'checkpoints.jsonl'
  Set-ReleaseEnvironment 'HERMES_BUILD_COMMIT' $Commit
  Set-ReleaseEnvironment 'HERMES_DESKTOP_VARIANT' ''
  Set-ReleaseEnvironment 'HERMES_PAYLOAD_TAG' ''
  Set-ReleaseEnvironment '_HERMES_CHANNEL_REQUEST_JSON' ''
  $code=@'
import fs from 'node:fs';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {execFileSync} from 'node:child_process';
const [source,output,nativeDeps,commit,tooling]=process.argv.slice(1);
const stamps=await import(pathToFileURL(path.join(source,'apps/desktop/scripts/write-build-stamp.mjs')));
const resolved=stamps.resolveStamp({repoRoot:source,execFn:(argv,opts)=>{
  const started=Date.now();
  try{return execFileSync(argv[0],argv.slice(1),{encoding:'utf8',stdio:['ignore','pipe','pipe'],timeout:5000,...opts}).trim();}
  catch(error){console.error(`Desktop identity ${argv.slice(1).join(' ')} failed after ${Date.now()-started}ms: ${String(error.stderr||error.message).trim()}`);throw error;}
}});
if(resolved.commit!==commit || resolved.dirty)throw Error('Desktop source differs from the requested clean commit');
const built=stamps.buildStampPayload(resolved);
const inputs=path.join(output,'inputs');stamps.writeDesktopStamp(inputs,built);
const app=path.join(output,'apps/desktop');
const {buildDesktop}=await import(pathToFileURL(path.join(source,'scripts/build/desktop.mjs')));
await buildDesktop({source,out:path.join(app,'dist'),icons:source,stamp:path.join(inputs,'install-stamp.json'),nativeDeps});
fs.copyFileSync(path.join(source,'apps/desktop/package.json'),path.join(app,'package.json'));
// Stage the development identity module and its transitive dependencies in the final app tree.
const {stageDesktopIdentityClosure}=await import(pathToFileURL(path.join(tooling,'apps/desktop/scripts/stage-desktop-identity.mjs')));
const identityClosure=stageDesktopIdentityClosure({source,app});
const {checkDesktopLaunch}=await import(pathToFileURL(path.join(tooling,'apps/desktop/scripts/assert-dist-built.mjs')));
const launch=checkDesktopLaunch(path.join(app,'dist'));if(!launch.ok)throw Error(launch.error);
fs.writeFileSync(path.join(output,'result.json'),JSON.stringify({result:'DESKTOP_CHECK_BUILT',commit,appRoot:app,stamp:built,identityClosure:identityClosure.copied.map(file=>path.relative(output,file)),scope:'Desktop UI check; full bundled-runtime qualification remains separate',signing:'NOT_RUN',installation:'NOT_RUN',publication:'NOT_RUN'},null,2));
'@
  Report-Status 'Compiling the same Desktop source with prepared native inputs; no runtime preparation, package signing or installation.'
  Push-Location -LiteralPath $BuildSource
  try { Run $Node @('--input-type=module','-e',$code,$BuildSource,$Output,$nativeInputs,$Commit,$Repository) }
  finally { Pop-Location }
  Report-Status 'Desktop check build complete; this is not full bundled application qualification.'
}

function Assert-MsixWithoutUvCache([string]$Path) {
  Add-Type -AssemblyName System.IO.Compression.FileSystem
  $archive=[IO.Compression.ZipFile]::OpenRead($Path)
  try {
    foreach($entry in $archive.Entries){
      if($entry.FullName -match '(?i)(^|[/\\])uv-cache([/\\]|$)'){
        throw "MSIX contains forbidden uv-cache content: $($entry.FullName). Repackage with the pinned native Windows tooling. Preserve shared caches."
      }
    }
  } finally {$archive.Dispose()}
}

function Initialize-PinnedWorkspaceAgentDependencies {
  if(!$RuntimeRoot -or $WhatIfPreference){return}
  # Workspace is linked from its canonical checkout. Shared renderer imports
  # resolve from the physical sibling Agent, not the detached packaging source.
  $agent=Join-Path $RuntimeRoot 'hermes-agent'
  $head=& git.exe -C $agent rev-parse HEAD
  if($LASTEXITCODE -ne 0 -or $head -cne $script:SourceBinding.hermesGitlink){
    throw 'Initialize the exact Runtime-pinned Agent checkout for shared renderer dependencies.'
  }
  $tracked=& git.exe -C $agent status --porcelain --untracked-files=no
  if($LASTEXITCODE -ne 0 -or $tracked){throw 'Shared renderer Agent checkout has tracked changes.'}
  $driver=Join-Path $agent 'scripts/build/node-deps.mjs'
  if(!(Test-Path -LiteralPath $driver -PathType Leaf)){throw 'Pinned Agent dependency driver is missing.'}
  # VS replaces PATH. Use the same PM-pinned npm as the isolated builder.
  $lock=Get-Content -LiteralPath (Join-Path $agent 'pm\lock.json') -Raw | ConvertFrom-Json
  $npmVersion=$lock.packages.npm.version
  $npm=Join-Path $BuildCache "tools\npm-$npmVersion-win32-x64\node_modules\npm"
  $cli=Join-Path $npm 'bin\npm-cli.js'
  $manifest=Join-Path $npm 'package.json'
  Assert-NoReparseAncestor $cli
  Assert-NoReparseAncestor $manifest
  if(!(Test-Path -LiteralPath $cli -PathType Leaf) -or !(Test-Path -LiteralPath $manifest -PathType Leaf) -or
     (Get-Content -LiteralPath $manifest -Raw | ConvertFrom-Json).version -cne $npmVersion){
    throw "Pinned npm $npmVersion is missing or inconsistent in the Desktop tool cache."
  }
  $savedNpm=$env:NPM_EXECPATH
  try{
    $env:NPM_EXECPATH=$cli
    Run $Node @($driver,'--source',$agent,'--reuse','--workspace','apps/desktop','--workspace','ui-tui','--workspace','web')
  }finally{
    $env:NPM_EXECPATH=$savedNpm
  }
  # Probe the actual cross-checkout importer rather than the build working dir.
  $probe="const p=require('node:path'),root=process.argv[1],resolved=require('node:module').createRequire(p.join(root,'apps/desktop/src/components/asimov/asimov-allocated-rail.tsx')).resolve('@phosphor-icons/react'),rel=p.relative(root,resolved);if(p.isAbsolute(rel)||rel.split(p.sep)[0]==='..')throw Error('Shared renderer dependency escaped pinned Agent checkout')"
  Run $Node @('-e',$probe,$agent)
}
function Initialize-PinnedWorkspaceRenderer([string]$Source) {
  if(!$RuntimeRoot -or $WhatIfPreference){return}
  $workspace=Join-Path $RuntimeRoot 'hermes-workspace'
  $gitlink=& git.exe -C $RuntimeRoot ls-tree $script:SourceBinding.runtimeHead -- hermes-workspace
  if($LASTEXITCODE -ne 0 -or $gitlink -cnotmatch '^160000 commit ([a-f0-9]{40})\s+hermes-workspace$'){
    throw 'Runtime release has no pinned Workspace renderer source.'
  }
  $expected=$Matches[1]
  if(!$script:SourceBinding.Contains('workspaceGitlink') -or $expected -cne $script:SourceBinding.workspaceGitlink){
    throw 'The pinned Workspace gitlink differs from the initial Runtime source binding.'
  }
  $head=& git.exe -C $workspace rev-parse HEAD
  if($LASTEXITCODE -ne 0 -or $head -cne $expected){
    throw 'Initialize the exact Runtime-pinned Workspace checkout before packaging Desktop.'
  }
  $tracked=& git.exe -C $workspace status --porcelain --untracked-files=no
  if($LASTEXITCODE -ne 0 -or $tracked){throw 'Workspace renderer has tracked changes; pin the clean release source.'}
  foreach($file in @('src/screens/operations-workbench/native-operations-read-view.tsx',
                     'src/screens/source-evidence/office-document-renderer-slot.tsx',
                     'scripts/pdf-renderer-assets.mjs')){
    if(!(Test-Path -LiteralPath (Join-Path $workspace $file) -PathType Leaf)){throw "Pinned Workspace renderer source missing: $file"}
  }
  if(!(Test-Path -LiteralPath (Join-Path $workspace 'node_modules') -PathType Container)){
    throw 'Install the pinned Workspace renderer dependencies using its lockfile before packaging Desktop.'
  }
  $target=[IO.Path]::GetFullPath($workspace).TrimEnd('\')
  $sibling=Join-Path (Split-Path -Parent $Source) 'hermes-workspace'
  if(!(Test-Path -LiteralPath $sibling)){
    $null=New-Item -ItemType Junction -Path $sibling -Target $target
  }
  $link=Get-Item -LiteralPath $sibling -Force
  if($link.LinkType -cne 'Junction' -or @($link.Target).Count -ne 1 -or
      [IO.Path]::GetFullPath([string]$link.Target).TrimEnd('\') -ine $target){
    throw 'Desktop build Workspace sibling is not the exact Runtime-pinned checkout; preserve and inspect it.'
  }
}
function Assert-MsixPinnedWorkspaceRenderer([string]$Path) {
  if(!$RuntimeRoot){return}
  Add-Type -AssemblyName System.IO.Compression.FileSystem
  $archive=[IO.Compression.ZipFile]::OpenRead($Path)
  try {
    $root='app/resources/app.asar.unpacked/dist/'
    $pdf=$archive.GetEntry($root+'vendor/pdf/pdf.worker.mjs')
    $operations=@($archive.Entries | Where-Object {
      $_.FullName -cmatch ('^'+[regex]::Escape($root)+'assets/native-operations-read-view-[^/]+\.js$') -and $_.Length -gt 0
    })
    if(!$pdf -or !$pdf.Length -or $operations.Count -ne 1){
      throw 'Final MSIX lost its Workspace Operations or Office/PDF renderer; refuse the standalone fallback for a Runtime release.'
    }
  } finally {$archive.Dispose()}
  if($BuildMode -eq 'Prod'){
    Run $BuildPython @('-I','-B','-S',(Join-Path $PSScriptRoot 'releases/windows_host.py'),'--package',$Path)
  }
}
function Assert-MsixRuntimeClosure([string]$Path) {
  # Validate the actual final unsigned package, including on same-run resume.
  Add-Type -AssemblyName System.IO.Compression.FileSystem
  $archive=[IO.Compression.ZipFile]::OpenRead($Path)
  try {
    $payload='app/resources/agent-payload/'
    $roots=@((Read-ZipText $archive ($payload+'venv/Lib/site-packages/hermes-agent.pth')) -split '\r?\n' | Where-Object {$_ -ne ''})
    if(($roots -join "`n") -cne "../../../hermes-agent`n../../../hermes-agent/semantier-runtime/src"){
      throw 'Final MSIX lost the sealed Agent/embedded Runtime relative import roots.'
    }
    foreach($entry in $archive.Entries){
      if($entry.FullName.Replace('\','/') -match '(?:^|/)plugins/tender_journey(?:/|$)'){
        throw "Final MSIX contains a built-in application: $($entry.FullName)"
      }
    }
    foreach($name in @('hermes-agent/semantier-runtime/src/services/deterministic_rule_evaluator.py','hermes-agent/plugins/sensevoice_stt/provider.py')){
      $entry=$archive.GetEntry($payload+$name)
      if(!$entry -or $entry.Length -le 0){throw "Final MSIX embedded Runtime payload missing: $name"}
    }
  } finally {$archive.Dispose()}
}
function Initialize-CommitInputs($record,$ElectronIdentity) {
  $source=[string]$record.source
  Initialize-BuildPreflight -NativeOnly:($BuildMode -ne 'Prod')
  Initialize-PinnedWorkspaceAgentDependencies
  if(!(Test-Path -LiteralPath $record.request)){
    Run $BuildPython @('-B',(Join-Path $source 'scripts\releases\semantier_windows.py'),
      '--source',$source,'--commit',$Commit,'--controller',$Commit,'--version',$record.version,
      '--base',$PublicBase,'--output',$record.request)
  }
  $request=Get-Content -LiteralPath $record.request -Raw | ConvertFrom-Json
  if($request.commit -cne $Commit -or $request.version -cne $record.version -or $request.publicBase -cne $PublicBase){throw 'Saved build request mismatch.'}
  $builder=Join-Path $source 'scripts\bundles\desktop.py'
  if(!(Test-Path -LiteralPath $record.prepared)){
    $payload=Join-Path $source 'apps\desktop\build\agent-payload'
    $retention=$payload+'.retention.json'
    if((Test-Path -LiteralPath $payload -PathType Container) -and
      @(Get-ChildItem -LiteralPath $payload -Force).Count -gt 0 -and
      !(Test-Path -LiteralPath $retention)) {
      # A failed cold preparation cannot publish its retention receipt. Preserve
      # that unadmitted output instead of forging ownership or deleting caches.
      $resolvedPayload=[IO.Path]::GetFullPath($payload)
      $expectedPayload=[IO.Path]::GetFullPath((Join-Path $source 'apps\desktop\build\agent-payload'))
      $savedPayload=[IO.Path]::GetFullPath((Join-Path $Output ('interrupted-payload-'+[Guid]::NewGuid().ToString('N'))))
      $runRoot=[IO.Path]::GetFullPath($Output).TrimEnd('\')+'\'
      if($resolvedPayload -cne $expectedPayload -or !$savedPayload.StartsWith($runRoot,[StringComparison]::OrdinalIgnoreCase) -or
        ((Get-Item -LiteralPath $payload -Force).Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw 'Interrupted payload preservation path is unsafe; inspect manually.'
      }
      Report-Status ('Preserving unadmitted interrupted payload at '+$savedPayload+'; npm dependencies and shared caches remain in place.')
      Move-Item -LiteralPath $resolvedPayload -Destination $savedPayload
    }
    Report-Status 'Preparing dependencies through the existing native builder; its receipts determine cache HIT/MISS.'
    $electronArgs=@()
    if($ElectronIdentity){$electronArgs=@('--electron-dist',$ElectronIdentity.path)}
    if($source -ieq (Get-RetainedSourcePath $Output)){$electronArgs+='--clean'}
    Run $BuildPython (@('-B',$builder,'--repo',$source,'--channel-request',$record.request,'--variant','bundled',
      '--prepare-only','--work',(Split-Path -Parent $record.prepared),'--cache',$BuildCache)+$electronArgs)
  }
  if($ElectronIdentity){Confirm-PreparedElectronDistribution $record $ElectronIdentity}
}
function Confirm-PreparedElectronDistribution($record,$ElectronIdentity) {
  $prepared=Get-Content -LiteralPath $record.prepared -Raw | ConvertFrom-Json
  if($prepared.request.source -cne $record.source -or $prepared.request.commit -cne $record.commit){throw 'Prepared Desktop request differs from the selected Electron source.'}
  $manifest=[IO.Path]::GetFullPath([string]$prepared.packager)
  $expected=[IO.Path]::GetFullPath((Get-DeploymentPath $Output 'desktop-job\packager\prepared.json'))
  if($manifest -ine $expected -or (Hash $manifest) -cne $prepared.digests.PSObject.Properties[$manifest].Value){throw 'Prepared Electron manifest differs from the sealed build inputs.'}
  $bound=Get-Content -LiteralPath $manifest -Raw | ConvertFrom-Json
  $electronPath=[IO.Path]::GetFullPath([string]$bound.electron)
  $expectedElectron=[IO.Path]::GetFullPath((Join-Path (Split-Path -Parent $manifest) 'electron-native'))
  $tree=$bound.files | Where-Object {$_.path -ieq $electronPath} | Select-Object -First 1
  if($electronPath -ine $expectedElectron -or !$tree -or !$tree.digest){throw 'Prepared inputs did not bind the custom Electron distribution.'}
  $staged=Get-ElectronDistributionIdentity $electronPath $ElectronIdentity.version
  if($staged.treeSha256 -cne $ElectronIdentity.treeSha256){throw 'Prepared Electron bytes differ from the selected distribution.'}
  Write-RunEvent @{type='electron-runtime';at=[DateTime]::UtcNow.ToString('o');version=$ElectronIdentity.version;
    source=$ElectronIdentity.path;sourceTreeSha256=$ElectronIdentity.treeSha256;electronExeSha256=$ElectronIdentity.electronSha256;
    prepared=$electronPath;preparedTreeSha256=$tree.digest}
}
function Build-CommitPackage {
  if($Commit -cnotmatch '^[a-f0-9]{40}$'){throw '-Commit requires a complete 40-character Git commit.'}
  $resolved=& git.exe -C $Repository rev-parse --verify ($Commit+'^{commit}')
  if($LASTEXITCODE -ne 0 -or $resolved -cne $Commit){throw 'Requested commit is not available locally; fetch it first.'}
  $electronIdentity=$null
  if($ElectronDist){
    $packageJson=& git.exe -C $Repository show ($Commit+':apps/desktop/package.json')
    if($LASTEXITCODE -ne 0){throw 'Cannot read pinned Electron version from the selected Desktop source.'}
    $electronVersion=[string](($packageJson -join "`n") | ConvertFrom-Json).devDependencies.electron
    if($electronVersion -cnotmatch '^\d+\.\d+\.\d+$'){throw 'Pinned Electron version is not exact.'}
    $electronIdentity=Get-ElectronDistributionIdentity $ElectronDist $electronVersion
  }
  if($WhatIfPreference){
    [ordered]@{commit=$Commit;builder='existing scripts/bundles/desktop.py --prepare-only / --prepared';
      version='reserve next version using existing next-windows-build-version.ps1; reuse on resume';
      source=$script:SourceBinding;localBuildSource=$BuildSource;credentialsEnv=$CredentialsEnv;python=$BuildPython;node=$Node;
      electronDistribution=$electronIdentity;supersededBuildOutput=$SupersededBuildOutput;mode=$BuildMode;
      verification=($(if($BuildMode -eq 'Beta'){'SKIPPED_BETA'}else{'REQUIRED_PROD'}));cache=$BuildCache;
      output=$Output;profileBackup=(Get-ProfileBackupPath $Output);publish=(!$LocalOnly -and !$BuildOnly);unsignedOnly=[bool]$BuildOnly} | ConvertTo-Json
    return
  }
  if(!(Test-Path -LiteralPath $BuildPython -PathType Leaf)){throw 'Existing build Python is unavailable; specify -BuildPython.'}
  if($NewRun -and $script:explicitOutput -and (Test-Path -LiteralPath $Output)){throw '-NewRun requires a fresh -Output directory.'}
  Initialize-DeploymentDirectory $Output
  $script:statusLog=Get-DeploymentPath $Output 'checkpoints.jsonl'
  Assert-LocalPreparationHistory
  $record=Read-CommitBuild $script:statusLog
  if($record -and ($record.commit -cne $Commit -or $record.publicBase -cne $PublicBase -or $record.cache -cne $BuildCache -or $record.source -cne $BuildSource)){
    throw 'Saved build configuration differs. Use -NewRun or a fresh -Output.'
  }
  $inputRecord=[ordered]@{python=(Hash $BuildPython);node=(Hash $Node);
    driver=(Hash (Join-Path $Repository 'scripts\bundles\desktop.py'));
    runner=(Hash (Join-Path $Repository 'apps\desktop\scripts\run-electron-builder.mjs'));
    operator=(Hash $PSCommandPath);lock=(Hash (Join-Path $Repository 'pm\lock.json'))}
  if($electronIdentity){$inputRecord.electronDistribution=$electronIdentity}
  $inputs=$inputRecord | ConvertTo-Json -Compress
  if($record){
    foreach($entry in @{request='channel-request.json';prepared='desktop-job\prepared.json';msix='unsigned.msix'}.GetEnumerator()){
      if($record.($entry.Key) -ine (Get-DeploymentPath $Output $entry.Value)){throw 'Saved build output escaped the selected run.'}
      Assert-NoReparseAncestor $record.($entry.Key)
    }
    if(!$record.PSObject.Properties['inputs']){throw 'Saved input identity missing.'}
    if(Get-AuthenticatedToolingContinuation){Confirm-ToolingContinuation $record $inputs}
    else {Confirm-ToolingTransition $record $inputs}
  }
  if($record -and $record.stage -eq 'cancelled'){
    throw 'This tooling-only version reservation was cancelled. Resume the application source commit and its original run instead.'
  }
  if($ToolingQualification -and !$record){throw 'Tooling transition cannot create a reservation.'}
  if($record -and !$ToolingQualification -and (Test-LocalCommitRecoveryMode) -and
    ($record.stage -ceq 'built' -or ($record.stage -ceq 'reserved' -and (Test-Path -LiteralPath $record.request -PathType Leaf)))){
    # Residue recovery verifies BuildId before Build-CommitPackage returns the retained request.
    $script:BuildId=Resolve-LocalReservedBuildId $record $BuildId $script:ExplicitBuildId
  }
  $source=if($record){[string]$record.source}else{$BuildSource}
  $null=Assert-LocalWindowsPath $source
  Initialize-LocalBuildSource $source $Commit
  Initialize-PinnedWorkspaceRenderer $source
  if($RuntimeRoot -and $BuildMode -eq 'Prod' -and !$WhatIfPreference){
    Run $Node @('--test',(Join-Path $source 'scripts/releases/accept-installed.test.cjs'))
    if(!$record -or $record.stage -ne 'built'){
      Run $BuildPython @('-I','-B','-S',(Join-Path $source 'scripts/releases/windows_host.py'),'--inputs',(Join-Path $BuildCache 'python/runtime/semantier-live-assets'))
    }
  }
  if($script:nativePreflight){Write-RunEvent @{type='native-preflight';preflight=$script:nativePreflight;at=[DateTime]::UtcNow.ToString('o')}}
  Reset-StalePreparation (Get-DeploymentPath $Output 'desktop-job\prepared.json')
  if(!$record){
    $reservation=@{}
    if($ExpectedVersion){
      if($RebuildLocalVersion){$reservation.RetryVersion=([Version]$ExpectedVersion).ToString(3)}
      else{$reservation.ExpectedNextVersion=([Version]$ExpectedVersion).ToString(3)}
    }
    $next=& (Join-Path $PSScriptRoot 'next-windows-build-version.ps1') -State $VersionState -SourceCommit $Commit @reservation
    $record=[pscustomobject]@{inputs=$inputs;commit=$Commit;version=[string]$next;source=$source;publicBase=$PublicBase;cache=$BuildCache;
      request=(Get-DeploymentPath $Output 'channel-request.json');prepared=(Get-DeploymentPath $Output 'desktop-job\prepared.json');
      msix=(Get-DeploymentPath $Output 'unsigned.msix');sha256='';stage='reserved'}
    Write-RunEvent @{type='build';build=$record;at=[DateTime]::UtcNow.ToString('o')}
    Report-Status ('Reserved version '+$record.version+' for '+$Commit)
  }
  if($record.stage -eq 'built'){
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $package=[IO.Compression.ZipFile]::OpenRead($record.msix)
    try{[xml]$manifest=Read-ZipText $package 'AppxManifest.xml'}finally{$package.Dispose()}
    if($manifest.Package.Identity.Publisher -cne $publisher){
      Report-Status 'Existing unsigned MSIX has the wrong Publisher; repackaging the same version with cached build products.'
      $record.stage='publisher-repackage-required'
      Write-RunEvent @{type='build';build=$record;at=[DateTime]::UtcNow.ToString('o')}
    }
  }
  if($record.stage -eq 'built'){
    if($BuildMode -eq 'Prod' -and (Hash $record.msix) -cne $record.sha256){throw 'Checkpoint unsigned MSIX integrity mismatch.'}
    Assert-MsixWithoutUvCache $record.msix
    Assert-MsixRuntimeClosure $record.msix
    Assert-MsixPinnedWorkspaceRenderer $record.msix
    if($electronIdentity){Initialize-CommitInputs $record $electronIdentity}
    elseif(!$BuildOnly -and !$AcceptanceNodeModules -and !$ExpressLocalUpdate){Initialize-CommitInputs $record}
    Report-Status 'Reusing checkpointed unsigned MSIX; no rebuild.'
    return $record
  }
  Initialize-CommitInputs $record $electronIdentity
  # --prepared performs the builder's own source-bound integrity checks. Never
  # delete a rejected preparation or silently reinstall all dependencies.
  Initialize-ReactCompilerCache $source
  Report-Status 'Building one complete unsigned MSIX from validated prepared inputs.'
  # Sign only the finished distribution MSIX later. Do not let builder
  # certificate discovery or inherited Azure credentials sign every payload PE.
  $signingNames=@(Get-ChildItem Env: | Where-Object {$_.Name -match '^(AZURE_|CSC_|WIN_CSC_)'} | ForEach-Object {$_.Name})
  $signingNames=@($signingNames+'CSC_IDENTITY_AUTO_DISCOVERY' | Select-Object -Unique)
  $signingEnvironment=@{}
  foreach($name in $signingNames){
    $signingEnvironment[$name]=[Environment]::GetEnvironmentVariable($name,'Process')
    [Environment]::SetEnvironmentVariable($name,$null,'Process')
  }
  try {
    [Environment]::SetEnvironmentVariable('CSC_IDENTITY_AUTO_DISCOVERY','false','Process')
    # This single-MSIX lane deliberately skips afterPack's full payload walk,
    # PE repair/batch signing and digest refresh. No inner files are modified;
    # final MSIX signature validation and real installed acceptance follow.
    Report-Status 'Packaging only: afterPack payload scan/repair and inner binary signing disabled; signing the final MSIX only.'
    $packagingDriver=Join-Path $Repository 'scripts\bundles\desktop.py'
    $packagingRunner=Join-Path $Repository 'apps\desktop\scripts\run-electron-builder.mjs'
    $toolingHead=& git.exe -C $Repository rev-parse HEAD
    if($LASTEXITCODE -ne 0){throw 'Cannot record packaging tooling commit.'}
    $tooling=[ordered]@{applicationCommit=$Commit;toolingCommit=$toolingHead;
      driverSha256=(Hash $packagingDriver);runnerSha256=(Hash $packagingRunner);
      deployScriptSha256=(Hash $PSCommandPath);version=$record.version;sharedSource=$script:SourceBinding}
    $record | Add-Member -NotePropertyName tooling -NotePropertyValue $tooling -Force
    Write-RunEvent @{type='tooling';at=[DateTime]::UtcNow.ToString('o');tooling=$tooling}
    Report-Status ('Application source '+$Commit+'; packaging tooling '+$toolingHead+'; preserving version '+$record.version)
    Run $BuildPython @('-B',$packagingDriver,'--prepared',$record.prepared,'--variant','bundled',
      '--packaging-controller',$packagingRunner,'--build-mode',$BuildMode,'--',
      '-c.win.sign=false','-c.forceCodeSigning=false','-c.afterPack=null',
      ('-c.msix.publisher='+$publisher),'-c.msix.publisherDisplayName=Semantier Technology',
      ('-c.msix.displayName=Semantier Agent '+$record.version))
  } finally {
    foreach($name in $signingNames){[Environment]::SetEnvironmentVariable($name,$signingEnvironment[$name],'Process')}
  }
  $release=Join-Path $source 'apps\desktop\release'
  $packages=@(Get-ChildItem -LiteralPath $release -File -Filter '*.msix' | Where-Object {$_.Name -like ('*'+$record.version+'*')})
  if($packages.Count -ne 1){throw 'Expected exactly one newly built version-matching MSIX.'}
  if($BuildMode -eq 'Prod'){
  $request=Get-Content -LiteralPath $record.request -Raw | ConvertFrom-Json
  Add-Type -AssemblyName System.IO.Compression.FileSystem
  $zip=[IO.Compression.ZipFile]::OpenRead($packages[0].FullName)
  try{
    $stamp=Read-ZipText $zip 'app/resources/install-stamp.json' | ConvertFrom-Json
    [xml]$packageManifest=Read-ZipText $zip 'AppxManifest.xml'
    if($packageManifest.Package.Properties.DisplayName -cne ('Semantier Agent '+$record.version)){
      throw 'New MSIX display name does not match Semantier Agent and the application version.'
    }
  }
  finally{$zip.Dispose()}
  if($stamp.commit -cne $Commit -or $stamp.dirty -or $stamp.channelBuild.buildId -cne $request.buildId){throw 'New MSIX source/build stamp mismatch.'}
  }
  Assert-MsixWithoutUvCache $packages[0].FullName
  Assert-MsixRuntimeClosure $packages[0].FullName
  Assert-MsixPinnedWorkspaceRenderer $packages[0].FullName
  Copy-Item -LiteralPath $packages[0].FullName -Destination $record.msix
  $record.sha256=Hash $record.msix;$record.stage='built'
  Write-RunEvent @{type='build';build=$record;at=[DateTime]::UtcNow.ToString('o')}
  return $record
}
function Publish-IndependentSetup {
  if(!$script:explicitOutput){
    $Output=Join-Path 'D:\repo\deliverables\work' ('ecs-setup-'+(Get-Date -Format 'yyyyMMdd-HHmmss')+'-'+[Guid]::NewGuid().ToString('N').Substring(0,8))
  }
  $script:runBinding=([ordered]@{kind='setup';localSetup=[bool]$LocalSetup;signer=$Thumbprint;target=$SshTarget;root=$RemoteRoot;origin=$PublicBase;forceRebuild=[bool]$UpdateSetup;previousSetupSha256=$OssPreviousSetupSha256;implementation='winhttp-framework-asimov-v2';contract='cloud-channel-oss-native-v3'} | ConvertTo-Json -Compress)
  if($WhatIfPreference){[ordered]@{kind='Setup only';output=$Output;update=[bool]$UpdateSetup;stages=$(if($LocalSetup){@('build signed offline Setup','verify signature and adjacent-file contract')}else{@('reuse or build signed Setup','verify signature and download contract','SFTP upload Setup only','activate Setup only')});msix='UNCHANGED';CH2='UNCHANGED'} | ConvertTo-Json;return}
  if(!$NewRun -and !$script:explicitOutput -and (Test-Path -LiteralPath (Split-Path -Parent $Output))){
    foreach($candidate in (Get-ChildItem 'D:\repo\deliverables\work' -Directory -Filter 'ecs-setup-*' | Sort-Object LastWriteTime -Descending)){
      $log=Get-DeploymentPath $candidate.FullName 'checkpoints.jsonl'
      if(!(Test-Path -LiteralPath $log)){continue}
      $last=Read-RunCheckpoint $log
      if($last -and $last.binding -ceq $script:runBinding){
        if(!$last.completed.PSObject.Properties['finished']){$Output=$candidate.FullName}
        break
      }
    }
  }
  Initialize-DeploymentDirectory $Output
  $script:statusLog=Get-DeploymentPath $Output 'checkpoints.jsonl'
  $script:checkpoints=@{}
  $receipt=[ordered]@{kind='setup';result='IN_PROGRESS';setupExe=$null;publication='NOT_STARTED';MSIX='UNCHANGED';CH2='UNCHANGED';toolingCommit=(& git.exe -C $Repository rev-parse HEAD)}
  if(Test-Path -LiteralPath $script:statusLog){
    $saved=Read-RunCheckpoint $script:statusLog
    if($saved){
      if($saved.binding -cne $script:runBinding){throw 'Setup run configuration changed; use -NewRun.'}
      foreach($property in $saved.completed.PSObject.Properties){$script:checkpoints[$property.Name]=$property.Value}
      foreach($property in $saved.receipt.PSObject.Properties){$receipt[$property.Name]=$property.Value}
    }
  }
  $setupLease=$null
  try {
    if($OssPreviousSetupSha256 -and ($LocalOnly -or $LocalSetup -or $OssPreviousSetupSha256 -cnotmatch '^[a-f0-9]{64}$')){throw 'Setup replacement requires an exact previous public Setup hash'}
    $leasePath=Join-Path $BuildCache '.desktop-build.lock'
    Assert-NoReparseAncestor $leasePath
    $setupLease=[IO.File]::Open($leasePath,'OpenOrCreate','ReadWrite','None');$setupLease.Lock(0,1)
    Report-Status 'Independent Setup release; application version, MSIX and user profile remain unchanged.'
    $setup=Prepare-IndependentSetup
    if($LocalOnly){$receipt.result='SETUP_LOCAL_VERIFIED';Complete-Checkpoint 'finished';return}
    . (Join-Path $PSScriptRoot 'deploy-ecs-channel1.ps1')
    $receipt.publication=Invoke-OssByteOperation 'setup' $setup '' (Get-DeploymentPath $Output 'oss-setup.json')
    $receipt.setupObject='https://assets.semantier.cn/releases/installers/semantier-setup-ch1.exe'
    # Preserve the old ECS Setup until public entrypoints have cut over.
    Complete-Checkpoint 'published'
    $receipt.result='SETUP_PUBLISHED_VERIFIED'
    Complete-Checkpoint 'finished'
  } catch {
    $receipt.result='FAIL';$receipt.error=$_.Exception.Message;Report-Status ('FAILED: '+$_.Exception.Message);throw
  } finally {
    if($script:ossSession){Stop-OssSession}
    if($setupLease){$setupLease.Dispose()}
    $receipt.finishedAt=[DateTime]::UtcNow.ToString('o')
    Save-Json $receipt (Get-DeploymentPath $Output 'result.json')
    [IO.File]::WriteAllText((Get-DeploymentPath $Output 'release-note.md'),"Result: $($receipt.result)`nArtifact: Setup EXE`nSetup: $($receipt.setupExe)`nPublication: $($receipt.publication)`nMSIX: unchanged`nCH2: unchanged`n",$utf8)
    Report-Status ('Finished: '+$receipt.result)
    Write-Host "Result and evidence: $Output"
  }
}
. (Join-Path $PSScriptRoot 'deploy-ecs-continuation.ps1')
try {
if($RetireRollbackBuild -or $RetireRollbackSha256){
  $allowed=@('RetireRollbackBuild','RetireRollbackSha256','ExpectedChannelSha256','Output','BuildMode','Repository','BuildPython','Node','CredentialsEnv','IdentityFile','RemoteRoot','SshTarget','WhatIf','Confirm')
  foreach($key in $PSBoundParameters.Keys){if($key -notin $allowed){throw "Retirement cannot combine release modes or inputs: $key"}}
  if(!$PSBoundParameters.ContainsKey('Output')){throw 'Retirement requires the existing release -Output.'}
  Invoke-RollbackRetirement
  return
}
if($ResumeSigned){
  if(!$PSBoundParameters.ContainsKey('Output') -or $BuildMode -cne 'Prod' -or $Latest -or $Commit -or $NewRun -or $SetupOnly -or $UpdateSetup -or $LocalOnly -or $BuildOnly){throw 'Use -ResumeSigned -Output <retained-run> -BuildMode Prod; no build, sync or install modes.'}
  $allowed=@('ResumeSigned','Output','BuildMode','Repository','BuildPython','AcceptanceNodeModules','SignTool','Node','IdentityFile','CredentialsEnv','WhatIf','Confirm')
  foreach($key in $PSBoundParameters.Keys){if($key -notin $allowed){throw "Signed resume cannot override bound release input: $key"}}
  if(!$Repository){$Repository=Split-Path -Parent $PSScriptRoot}
  Restore-SignedRelease
}
if($NativeUpdateFrom -and $ExpectedVersion -and !$FirstChannel1Head -and !$ForwardOnly -and
   (!$PSBoundParameters.ContainsKey('Output') -or (Get-ReleaseDirectoryVersion $Output))){
  $work='D:\repo\deliverables\work'
  $versionRoot=if($PSBoundParameters.ContainsKey('Output')){$Output}else{Join-Path $work ('SemantierAgent-'+$ExpectedVersion)}
  $predecessorRoot=Join-Path $work ('SemantierAgent-'+$NativeUpdateFrom)
  if(!(Get-ReleaseDirectoryVersion $versionRoot) -or !(Get-ReleaseDirectoryVersion $predecessorRoot)){
    throw 'A versioned baseline requires canonical target and predecessor versions.'
  }
  $existingBaseline=Join-Path $versionRoot 'baseline\SemantierAgent.msix'
  $publishedProduct=Get-DeploymentPath $predecessorRoot 'SemantierAgent.msix'
  $defaultBaseline=if(Test-Path -LiteralPath $existingBaseline -PathType Leaf){$existingBaseline}else{$publishedProduct}
  if(!$ChannelRecoveryMsix -and !$RecoveryMsix -and (Test-Path -LiteralPath $defaultBaseline -PathType Leaf)){
    $ChannelRecoveryMsix=$defaultBaseline
    if(!$SkipLocalInstall){$RecoveryMsix=$defaultBaseline}
  }
}
Assert-NativeReleaseOptions
if($ForwardOnly -and (!($PSBoundParameters.ContainsKey('Msix')) -or !($PSBoundParameters.ContainsKey('Output')))){
  throw 'ForwardOnly requires the exact signed input and a separate publication output.'
}
if($NativePublishOnly -and !$NativeUpdateFrom -and !$FirstChannel1Head){throw '-NativePublishOnly requires the bound native release preflight.'}
if($Latest){
  if($Commit -or $SetupOnly -or $LocalSetup -or $UpdateSetup -or $PreflightOnly -or $PSBoundParameters.ContainsKey('Msix')){
    throw '-Latest is for a Runtime-pinned commit build only; do not combine with -Commit, Setup, preflight-only or a fixed MSIX.'
  }
  if($WhatIfPreference){$null=Sync-GitHubLatestSource '' '';return}
  $runtime=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
  $Commit=Sync-GitHubLatestSource $runtime $PSCommandPath
}
if($ExpressLocalUpdate -and !$Commit -and !$PSBoundParameters.ContainsKey('Msix')){
  $checkout=if($Repository){$Repository}else{Split-Path -Parent $PSScriptRoot}
  $Commit=Get-SourceGit $checkout @('rev-parse','HEAD')
}
if($BuildOnly -and (!$Commit -or $SetupOnly -or $LocalSetup -or $UpdateSetup -or $PreflightOnly)){throw '-BuildOnly requires -Commit and cannot be combined with Setup or preflight modes.'}
if($SkipLocalInstall -and ($BuildOnly -or $LocalOnly -or $DesktopOnly -or $SetupOnly -or $LocalSetup -or $UpdateSetup -or ($PreflightOnly -and !(($NativeUpdateFrom -or $FirstChannel1Head) -and $OssSetupQualification)))){throw '-SkipLocalInstall is for MSIX publication only.'}
$script:explicitOutput=$PSBoundParameters.ContainsKey('Output')
if($ExpectedVersion -and !$script:explicitOutput){
  $Output=Join-Path 'D:\repo\deliverables\work' ('SemantierAgent-'+$ExpectedVersion)
  if(!(Get-ReleaseDirectoryVersion $Output)){throw 'ExpectedVersion must be a canonical four-component Windows version.'}
}
$directoryVersion=Get-ReleaseDirectoryVersion $Output
if($directoryVersion -and (!($NativeUpdateFrom -or $FirstChannel1Head -or $ExpressLocalUpdate) -or $directoryVersion.ToString() -cne $ExpectedVersion)){
  throw 'Versioned release directory must match -ExpectedVersion.'
}
if($directoryVersion){
  if([IO.Path]::GetDirectoryName([IO.Path]::GetFullPath($Output)) -ine 'D:\repo\deliverables\work'){
    throw 'Versioned release directory must be directly under the Windows work root.'
  }
  if($NewRun -and (Test-Path -LiteralPath $Output)){
    throw 'Release directory already exists. Resume the exact version without -NewRun.'
  }
}
Initialize-ReleasePaths
# Check publication-only helper files before native preflight, reservation, build or signing.
# Local-only, unsigned-build, Desktop-only and Setup-only operations do not use this owner.
if(!$LocalOnly -and !$BuildOnly -and !$DesktopOnly -and !$SetupOnly -and !$LocalSetup -and !$UpdateSetup -and (!$PreflightOnly -or $NativePublishOnly)){
  $null=Get-EcsCapacitySources
}
if(($NativeUpdateFrom -or $FirstChannel1Head) -and !$WhatIfPreference){
  . (Join-Path $PSScriptRoot 'deploy-ecs-channel1.ps1')
  $script:sshOptions=Get-EcsSshOptions
  if(!$FirstChannel1Head -and (Test-NativeCompletedRelease)){return}
  if($directoryVersion -and $NativeUpdateFrom -and !$ForwardOnly){
    $retainedBaseline=Join-Path $Output 'baseline\SemantierAgent.msix'
    Assert-NoReparseAncestor $retainedBaseline
    if(Test-Path -LiteralPath $retainedBaseline -PathType Leaf){
      $script:ChannelRecoveryMsix=$retainedBaseline
      if(!$SkipLocalInstall){$script:RecoveryMsix=$retainedBaseline}
    }
  }
  $script:nativePreflight=Test-NativeReleasePreflight
  if($directoryVersion -and $NativeUpdateFrom -and !$PreflightOnly -and !$ForwardOnly){
    Set-VersionedReleaseBaseline $script:nativePreflight
  }
  if($PreflightOnly){
    Initialize-DeploymentDirectory $Output
    Save-Json $script:nativePreflight (Get-DeploymentPath $Output 'native-preflight.json')
    Report-Status 'Read-only OSS release preflight passed; no version reservation, build, signing, upload or installation.'
    return
  }
}
if($NativePublishOnly -and $OssSetupQualification -and !$WhatIfPreference){Start-OssSession}
if($Commit){
  if(!$NewRun -and !$script:explicitOutput -and !$directoryVersion){
    foreach($candidate in (Get-ChildItem -LiteralPath (Split-Path -Parent $Output) -Directory -Filter 'ecs-deploy-*' | Sort-Object LastWriteTime -Descending)){
      $log=Get-DeploymentPath $candidate.FullName 'checkpoints.jsonl';$record=Read-CommitBuild $log
      if($record -and $record.commit -ceq $Commit){
        $checkpoint=if(Test-Path -LiteralPath $log){Read-RunCheckpoint $log}else{$null}
        if(!$checkpoint -or !$checkpoint.completed.PSObject.Properties['finished']){$script:Output=$candidate.FullName}
        break
      }
    }
  }
  $reuse=$BuildMode -ceq 'Prod' -and ($BuildOnly -or (Test-LocalCommitRecoveryMode))
  if($LocalProfileBackup){$null=Get-ProfileBackupPath $Output}
  Set-RunBuildSource -Reuse:$reuse
}
if($DesktopOnly){
  if(!$Commit){throw '-DesktopOnly requires an exact -Commit.'}
  if($BuildOnly -or $SetupOnly -or $LocalSetup -or $UpdateSetup -or $PreflightOnly){throw '-DesktopOnly cannot be combined with package/setup/preflight modes.'}
  Build-DesktopCheck
  return
}
$script:explicitOutput=$PSBoundParameters.ContainsKey('Output')
if($LocalSetup){
  $SetupOnly=$true;$UpdateSetup=$true;$LocalOnly=$true
  $SetupExe=Join-Path 'D:\repo\deliverables\cache\ecs-setup' 'semantier-setup-ch0.exe'
}
if(($SetupOnly -or $UpdateSetup) -and ($Commit -or $PreflightOnly)){throw 'Setup release is independent: do not combine -SetupOnly/-UpdateSetup with -Commit or -PreflightOnly.'}
if($PreflightOnly){
  if($WhatIfPreference){Write-Output 'Preflight only: Windows tools, VS/SDK discovery and official prebuilt cache; no version reservation or build.';return}
  Initialize-DeploymentDirectory $Output
  $script:statusLog=Get-DeploymentPath $Output 'checkpoints.jsonl'
  Initialize-BuildPreflight -NativeOnly:($BuildMode -ne 'Prod')
  return
}
if($Commit){
  $built=Build-CommitPackage
  if($WhatIfPreference){$built;return}
  if($BuildOnly){
    $unsigned=[ordered]@{result='UNSIGNED_LOCAL_BUILD';commit=$Commit;version=$built.version;unsignedMsix=$built.msix;
      sha256=$built.sha256;source=$built.source;binding=$script:SourceBinding;signing='NOT_RUN';installation='NOT_RUN';publication='NOT_RUN'}
    [IO.File]::WriteAllText((Get-DeploymentPath $Output 'result.json'),($unsigned | ConvertTo-Json -Depth 8),$utf8)
    Write-RunEvent @{type='build-only';at=[DateTime]::UtcNow.ToString('o');result=$unsigned}
    Report-Status 'Unsigned local build complete; signing, installation and publication were not run.'
    return
  }
  if(!$AcceptanceNodeModules){$AcceptanceNodeModules=Join-Path $built.source 'node_modules'}
  $Msix=$built.msix;$ExpectedInputSha256=$built.sha256;$SourceCommit=$Commit;$Version=$built.version+'.0'
  if($NativeUpdateFrom -and $Version -cne $ExpectedVersion){throw 'Built version differs from the explicit native release target.'}
  $buildRequest=Get-Content -LiteralPath $built.request -Raw | ConvertFrom-Json
  $BuildId=$buildRequest.buildId
}
if ([Environment]::OSVersion.Platform -ne [PlatformID]::Win32NT) { throw 'Run on native Windows.' }
if ($SshTarget -cnotmatch '^[A-Za-z0-9_.-]+@[A-Za-z0-9.-]+$' -or
    $RemoteRoot -cnotmatch '^/opt/[A-Za-z0-9_/-]+/releases$' -or $RemoteRoot.Contains('/../') -or
    $PublicBase -cne 'https://cloud.semantier.cn' -or $BuildId -cnotmatch '^(?:[a-f0-9]{32}|(?:0|[1-9][0-9]{0,4})(?:\.(?:0|[1-9][0-9]{0,4})){3})$' -or
    $SourceCommit -cnotmatch '^[a-f0-9]{40}$' -or $ExpectedInputSha256 -cnotmatch '^[a-f0-9]{64}$' -or
    $Version -cnotmatch '^\d+\.\d+\.\d+\.\d+$' -or $Thumbprint -cnotmatch '^[A-F0-9]{40}$') {
  throw 'Invalid release/SSH/path configuration. This script publishes CH1 only.'
}
$script:sshOptions=Get-EcsSshOptions
if($SetupOnly -or $UpdateSetup){Publish-IndependentSetup;return}
$plan = [ordered]@{input=$Msix;version=$Version;sourceCommit=$SourceCommit;ssh=$SshTarget;
  buildId=$BuildId;
  remoteRoot=$RemoteRoot;fixedMsixUrl="$PublicBase/releases/SemantierAgent.msix";
  profileBackup=(Get-ProfileBackupPath $Output);output=$Output;
  supersededBuildOutput=$SupersededBuildOutput;mode=$BuildMode;verification=($(if($BuildMode -eq 'Beta'){'SKIPPED_BETA'}else{'REQUIRED_PROD'}));stages=@('verify existing input','sign one MSIX','check independently published Setup',
    'back up profile','install and observe Electron/real PTY','SFTP reput upload with progress to unpublished directory',
    'verify remote hash','atomic replace stable MSIX and commit current channel metadata',
    $(if($VerifyPublicDownload){'explicit full public H3 download and hash'}else{'lightweight public H3 HEAD; no package body download'}),
    'verify live Landing before old-package cleanup')}
if($BuildMode -eq 'Beta'){$plan.stages=@('build/reuse without release verification','sign MSIX','back up profile','install MSIX','SFTP upload','atomic ECS activation; UNVERIFIED')}
if($ExpressLocalUpdate){$plan.verification='ARTIFACT_AND_INSTALL_ONLY';$plan.stages=@('verify package inputs','sign MSIX','back up profile','install MSIX','verify installed registration and signature')}
if($SkipLocalInstall){$plan.stages=@($plan.stages | Where-Object {$_ -notin @('back up profile','install MSIX','install and observe Electron/real PTY')});$plan.localAcceptance='SKIPPED_USER_REQUEST_NO_LOCAL_INSTALL'}
if ($WhatIfPreference) { if($ResumeSigned){$plan.stages=@('verify retained signed MSIX and critical contract','reuse signed checkpoint; no dependency/build/sign/install work','read current references and recover bounded capacity if necessary','resume upload; verify immutable closure; activate pointer last','verify H2 Range and H3; user update remains pending')}; $plan | ConvertTo-Json -Depth 5; return }
Report-Status 'Validating existing MSIX hash, source, identity and node-pty inputs; no dependency rebuild.'
Assert-MsixWithoutUvCache $Msix
if ($BuildMode -eq 'Prod' -and (!(Test-Path -LiteralPath $Msix -PathType Leaf) -or (Hash $Msix) -cne $(if($ResumeSigned){$script:resumeInputSha256}else{$ExpectedInputSha256}))) { throw 'Existing MSIX integrity check failed; no rebuild attempted.' }
$tools=@($SignTool,$Node)
foreach ($tool in $tools) {
  if (!(Test-Path -LiteralPath $tool -PathType Leaf)) { throw "Required existing tool unavailable: $tool" }
}
if($BuildMode -eq 'Prod' -and !$ExpressLocalUpdate){
  if(!$NativePublishOnly){
  if(!$AcceptanceNodeModules){throw 'Prod acceptance requires -AcceptanceNodeModules pointing to existing Windows dependencies, or a -Commit build worktree.'}
  $null=Assert-LocalWindowsPath $AcceptanceNodeModules
  if(!(Test-Path -LiteralPath (Join-Path $AcceptanceNodeModules '@playwright\test'))){throw 'Existing Windows Playwright dependencies unavailable; no npm installation attempted.'}
  }
  if(!$LocalOnly){
    & $BuildPython -B -c 'import curl_cffi'
    if($LASTEXITCODE -ne 0){throw 'Prod public checks need an existing Windows Python with curl_cffi; select it with -BuildPython. No dependencies installed.'}
  }
}
if($BuildMode -eq 'Prod'){
Add-Type -AssemblyName System.IO.Compression.FileSystem
$archive = [IO.Compression.ZipFile]::OpenRead($Msix)
try {
  [xml]$manifest = Read-ZipText $archive 'AppxManifest.xml'
  $stamp = Read-ZipText $archive 'app/resources/install-stamp.json' | ConvertFrom-Json
  if ($manifest.Package.Identity.Name -cne $identity -or $manifest.Package.Identity.Version -cne $Version -or
      $manifest.Package.Identity.Publisher -cne $publisher -or $manifest.Package.Identity.ProcessorArchitecture -cne 'x64' -or
      $stamp.commit -cne $SourceCommit -or $stamp.dirty -or $stamp.channelBuild.buildId -cne $BuildId -or
      $stamp.channelBuild.windowsVersion -cne $Version) { throw 'Package identity/version/source stamp mismatch.' }
  $asar = $archive.GetEntry('app/resources/app.asar')
  if (!$asar) { throw 'Electron ASAR missing.' }
  $reader = New-Object IO.BinaryReader($asar.Open())
  try {
    $null=$reader.ReadBytes(12); $length=$reader.ReadUInt32()
    if ($length -le 0 -or $length -gt 33554432) { throw 'Invalid ASAR index size.' }
    $index = [Text.Encoding]::UTF8.GetString($reader.ReadBytes($length)) | ConvertFrom-Json
    $pty = $index.files.dist.files.node_modules.files.'node-pty'.files
    if (!$pty.'package.json' -or !$pty.lib.files.'index.js') { throw 'node-pty package.json/index.js missing.' }
  } finally { $reader.Dispose() }
  foreach ($name in @('pty.node','conpty.node','conpty_console_list.node','winpty-agent.exe','winpty.dll','conpty/OpenConsole.exe','conpty/conpty.dll')) {
    $entry=$archive.GetEntry('app/resources/app.asar.unpacked/dist/node_modules/node-pty/prebuilds/win32-x64/'+$name)
    if (!$entry -or $entry.Length -le 0) { throw "node-pty native closure missing: $name" }
  }
} finally { $archive.Dispose() }
}
if (!$LocalOnly) {
  $null=Get-Command ssh.exe,sftp.exe -ErrorAction Stop
  Write-Host 'Checking native SSH access (enter the ECS password if prompted).'
  $null=Ssh "set -eu; test -d '$RemoteRoot/releases'; test ! -L '$RemoteRoot'; command -v sha256sum"
}
$bindingFields=[ordered]@{mode=$BuildMode;skipLocalInstall=[bool]$SkipLocalInstall;inputSha256=$ExpectedInputSha256;source=$SourceCommit;version=$Version;build=$BuildId;
  nativeUpdateFrom=$NativeUpdateFrom;expectedVersion=$ExpectedVersion;expectedChannelSha256=$ExpectedChannelSha256;
  nativePublishOnly=[bool]$NativePublishOnly;
  nativeUserData=$NativeUserData;recoveryMsix=$RecoveryMsix;profileSampleManifest=$ProfileSampleManifest;criticalFileManifest=$CriticalFileManifest;
  signer=$Thumbprint;target=$SshTarget;root=$RemoteRoot;origin=$PublicBase;profile=$UserProfile;
  setupContract='cloud-channel-oss-native-v3';channelContract='current-only-channel-metadata-v1';
  ossRuntimeRoot=$OssRuntimeRoot;ossWslDistro=$OssWslDistro;ossSetupQualification=[bool]$OssSetupQualification}
if($ExpressLocalUpdate){$bindingFields.expressLocalUpdate=$true}
if($ChannelRecoveryMsix){$bindingFields.channelRecoveryMsix=$ChannelRecoveryMsix}
if($ForwardOnly){$bindingFields.forwardOnly=$true}
$script:runBinding=Get-DeploymentBinding $Output
if (!$Commit -and !$NewRun -and !$directoryVersion -and !$PSBoundParameters.ContainsKey('Output')) {
  $candidates=Get-ChildItem -LiteralPath (Split-Path -Parent $Output) -Directory -Filter 'ecs-deploy-*' |
    Sort-Object LastWriteTime -Descending
  foreach($candidate in $candidates) {
    $savedPath=Get-DeploymentPath $candidate.FullName 'checkpoints.jsonl'
    if (!(Test-Path -LiteralPath $savedPath)) {continue}
    $saved=Read-RunCheckpoint $savedPath
    if($LocalProfileBackup){
      if(!(Test-DeploymentDirectoryName $candidate.FullName)){continue}
      $script:runBinding=Get-DeploymentBinding $candidate.FullName
    }
    if ($saved -and $saved.binding -ceq $script:runBinding) {
      if (!$saved.completed.PSObject.Properties['finished']) {$Output=$candidate.FullName}
      # A successful latest run starts fresh; do not revive older failed runs.
      break
    }
  }
}
Initialize-DeploymentDirectory $Output
$plan.output=$Output;$plan.profileBackup=Get-ProfileBackupPath $Output
if($LocalProfileBackup){$script:runBinding=Get-DeploymentBinding $Output}
$script:statusLog = Get-DeploymentPath $Output 'checkpoints.jsonl'
Report-Status "Input verification passed. Run log: $script:statusLog"
$receipt=[ordered]@{result='IN_PROGRESS';mode=$BuildMode;plan=$plan;unsignedSha256=$ExpectedInputSha256;CH2='UNCHANGED';
  reused=@('complete MSIX','npm dependencies','node-pty','Electron inputs','Python runtime/venv','uv cache','.NET/NuGet cache');
  signedMsix=$null;sha256=$null;localAcceptance=$null;publication='NOT_STARTED';
  h3='NOT_RUN';publicReadback='NOT_RUN';cleanup='NOT_STARTED';landingCutover='NOT_VERIFIED'}
if($LocalProfileBackup){$receipt.profileBackup=$plan.profileBackup}
if($NativeUpdateFrom){$receipt.nativePreflight=$script:nativePreflight;$receipt.llmCalls=0}
if($NativeUpdateFrom -and !$Commit){
  $receipt.tooling=@{applicationCommit=$SourceCommit;toolingCommit=$script:SourceBinding.toolingHermesHead;
    source=$script:SourceBinding;operatorSha256=(Hash $PSCommandPath);
    publisherSha256=(Hash (Join-Path $PSScriptRoot 'releases/channel1.py'));channel1Sha256=(Hash (Join-Path $PSScriptRoot 'deploy-ecs-channel1.ps1'))}
}
$invocationTooling=if($receipt.Contains('tooling')){$receipt.tooling}else{$null}
if($NativeUpdateFrom -and (Test-Path -LiteralPath (Get-DeploymentPath $Output 'result.json'))){
  $priorOutcome=Get-Content -LiteralPath (Get-DeploymentPath $Output 'result.json') -Raw | ConvertFrom-Json
  if($priorOutcome.result -in @('FAIL','STOP')){
    $receipt.previousFailure=@{result=$priorOutcome.result;error=$priorOutcome.error;finishedAt=$(if($priorOutcome.PSObject.Properties['finishedAt']){$priorOutcome.finishedAt}else{$null})}
  }
}
if($Commit -and $built.PSObject.Properties['tooling']){$receipt.tooling=$built.tooling}
$script:checkpoints=@{}
$checkpointPath=Get-DeploymentPath $Output 'checkpoints.jsonl'
$saved=Read-RunCheckpoint $checkpointPath
$rebound=$false
if($saved -and $saved.binding -cne $script:runBinding){
  $build=Read-CommitBuild $checkpointPath
  if(!(Test-UnsignedRepackageResume $saved $script:runBinding $build)){throw 'Run configuration changed. Use -NewRun or a new -Output.'}
  Write-RunEvent @{type='unsigned-repackage-binding';at=[DateTime]::UtcNow.ToString('o');previousBinding=$saved.binding;binding=$script:runBinding;reason='Same source/version; replacement unsigned build; no completed release stages'}
  Report-Status 'Adopting the replacement unsigned MSIX for the same source/version; no completed signing, installation or publication stages exist.'
  $saved=$null;$rebound=$true
}
if($LocalProfileBackup){
  Assert-LocalProfileBackupCheckpoint $saved
  if($saved -and $saved.completed.PSObject.Properties['backup']){$verifiedProfileFiles=@(Read-ProfileBackup $plan.profileBackup)}
}
if($saved) {
  # Generic local-only checkpoints predate native publication tooling receipts.
  # Their artifact/source/signature/installed-byte checks below still apply.
  if(!$ResumeSigned -and $saved.completed.PSObject.Properties['signed'] -and !($LocalOnly -and !$NativeUpdateFrom) -and $saved.receipt.tooling.toolingCommit -cne $script:SourceBinding.toolingHermesHead){Assert-SignedResumeContract $saved}
  foreach($property in $saved.completed.PSObject.Properties){$script:checkpoints[$property.Name]=$property.Value}
  $previous=$saved.receipt
  foreach($property in $previous.PSObject.Properties){$receipt[$property.Name]=$property.Value}
  Report-Status ('Resuming run; completed checkpoints: '+($script:checkpoints.Keys -join ', '))
} elseif(!$rebound -and (Test-Path -LiteralPath (Get-DeploymentPath $Output 'result.json'))) {
  # Explicitly selected older runs may predate checkpoints. Adopt only their
  # verified signed artifact; never infer local acceptance or publication.
  $previous=Get-Content -LiteralPath (Get-DeploymentPath $Output 'result.json') -Raw | ConvertFrom-Json
  if($previous.result -ceq 'UNSIGNED_LOCAL_BUILD'){
    $unsignedPath=if($previous.unsignedMsix){[IO.Path]::GetFullPath([string]$previous.unsignedMsix)}else{''}
    if($previous.commit -cne $SourceCommit -or $previous.version -cne ([Version]$Version).ToString(3) -or
      $previous.sha256 -cne $ExpectedInputSha256 -or $unsignedPath -ine [IO.Path]::GetFullPath($Msix)){
      throw 'Unsigned build receipt does not match the fixed signed input.'
    }
  } elseif($Commit -and (Preserve-LocalBuildPreparationFailure $previous $built)){
    Report-Status 'Reusing the exact rebuilt unsigned MSIX; retained pre-signing failure history, no signed checkpoint imported.'
  } elseif(!(Preserve-ToolingPreparationFailure $previous)){
    if(!$previous.PSObject.Properties['unsignedSha256'] -or !$previous.PSObject.Properties['plan'] -or
      !$previous.plan -or !$previous.plan.PSObject.Properties['sourceCommit'] -or
      !$previous.PSObject.Properties['sha256']){throw 'Older run has no verified release receipt; preserve and inspect.'}
    if($previous.unsignedSha256 -cne $ExpectedInputSha256 -or $previous.plan.sourceCommit -cne $SourceCommit){throw 'Older run source mismatch.'}
    $legacySigned=Get-DeploymentPath $Output 'SemantierAgent.msix'
    Assert-NoReparseAncestor $legacySigned
    $hasLegacyPath=$previous.PSObject.Properties['signedMsix'] -and $previous.signedMsix
    if($previous.sha256){
      if($previous.sha256 -cnotmatch '^[a-f0-9]{64}$' -or !(Test-Path -LiteralPath $legacySigned -PathType Leaf) -or
        (Hash $legacySigned) -cne $previous.sha256 -or ($hasLegacyPath -and $previous.signedMsix -ine $legacySigned)){
        throw 'Older run signed artifact differs from its verified receipt; preserve and inspect.'
      }
      $receipt.sha256=$previous.sha256;$script:checkpoints['signed']='imported-verified-hash'
    } elseif($hasLegacyPath -or (Test-Path -LiteralPath $legacySigned) -or (Test-Path -LiteralPath ($legacySigned+'.sha256'))){
      throw 'Older run has ambiguous signed artifact state; preserve and inspect.'
    }
  }
}
if($NativeUpdateFrom){
  $receipt.nativePreflight=$script:nativePreflight
  if($invocationTooling){$receipt.invocationTooling=$invocationTooling}
}
$receipt.result='IN_PROGRESS'
Write-RunEvent @{type='checkpoint';stage='resume-ready';binding=$script:runBinding;completed=$script:checkpoints;receipt=$receipt}
try {
  Save-Json $receipt (Get-DeploymentPath $Output 'result.json')
  $signed=Get-DeploymentPath $Output 'SemantierAgent.msix'
  $signingTime=$null
  Report-Status $(if($ForwardOnly){'Verifying and copying the existing signed MSIX.'}else{'Signing and verifying the distribution MSIX copy.'})
  if($script:checkpoints.ContainsKey('signed')) {
    if($BuildMode -eq 'Prod' -and (Hash $signed) -cne $receipt.sha256){throw 'Checkpoint signed MSIX hash changed.'}
    Require-Signature $signed
    Report-Status 'Reusing checkpointed signed MSIX; no re-signing.'
  } elseif($ForwardOnly) {
    Require-Signature $Msix
    Copy-Item -LiteralPath $Msix -Destination $signed
    if((Hash $signed) -cne $ExpectedInputSha256){throw 'Copied signed MSIX differs from verified input.'}
  } else {
    $signing=Start-DeploymentTimer
    Sign-Copy $Msix $signed
    $signingTime=Stop-DeploymentTimer $signing
  }
  $hash=Hash $signed
  $receipt.signedMsix=$signed; $receipt.sha256=$hash
  $sidecar=$signed+'.sha256'
  [IO.File]::WriteAllText($sidecar, "$hash  $([IO.Path]::GetFileName($signed))`n",[Text.Encoding]::ASCII)
  Complete-Checkpoint 'signed' $signingTime

  # Setup has its own release run; routine MSIX publication never builds it.
  . (Join-Path $PSScriptRoot 'deploy-ecs-channel1.ps1')
  if(!$LocalOnly -and $BuildMode -eq 'Prod') {
    Require-Signature $SetupExe
    $receipt.setupTransport=Test-OssSetupTransport $SetupExe
  }
  $receipt.setupExe=$SetupExe
  $receipt.setupAction='REUSE_INDEPENDENT_OSS_SETUP'
  # Stop only executables inside this registered package before copying its
  # existing profile. The acceptance app uses isolated state and cannot alter it.
  if($SkipLocalInstall) {
    $receipt.localAcceptance='SKIPPED_USER_REQUEST_NO_LOCAL_INSTALL'
    Report-Status 'Skipping local installation and acceptance as requested; installed application and profile remain untouched.'
  } elseif(!$script:checkpoints.ContainsKey('local')) {
  if($LocalProfileBackup -and !$script:checkpoints.ContainsKey('backup')){New-LocalProfileBackup}
  $registered=@(Get-AppxPackage -Name $identity)
  Report-Status 'Closing the installed application and backing up the user profile.'
  foreach ($package in $registered) {
    $prefix=$package.InstallLocation.TrimEnd('\')+'\'
    Get-Process | Where-Object { $_.Path -and $_.Path.StartsWith($prefix,[StringComparison]::OrdinalIgnoreCase) } | Stop-Process -Force
  }
  $backup=Get-ProfileBackupPath $Output
  $profileFiles=@()
  if($script:checkpoints.ContainsKey('backup')) {
    if($LocalProfileBackup){$profileFiles=$verifiedProfileFiles}else{$profileFiles=@(Read-ProfileBackup $backup)}
    Report-Status 'Reusing original verified profile backup.'
  } else {
    $profileFiles=@(Save-ProfileBackup $backup)
  }
  Report-Status 'Preparing clean local installation; preserving the backed-up user profile.'
  $installTime=$null
  if(!$script:checkpoints.ContainsKey('installed')) {
    $existing=@(Get-AppxPackage -Name $identity)
    $volumes=@(Get-AppxVolume)
    if($existing.Count -eq 1) {
      $installVolume=@($volumes | Where-Object {
        $existing[0].InstallLocation.StartsWith($_.PackageStorePath.TrimEnd('\')+'\',[StringComparison]::OrdinalIgnoreCase)
      })
    } else {$installVolume=@($volumes | Where-Object {$_.IsSystemVolume})}
    if($installVolume.Count -ne 1 -or $installVolume[0].IsOffline){throw 'Existing/system AppX installation volume is unavailable.'}
    if($BuildMode -eq 'Prod' -and (Test-Path -LiteralPath $backup)){Preserve-Databases 'verify'}
    Report-Status ('Installing on explicit AppX volume: '+$installVolume[0].PackageStorePath)
    if($LocalOnly){
      $installing=Start-DeploymentTimer
      Install-LocalPilotPackage $signed $installVolume[0]
    } else {
      Remove-ExistingAcceptancePackage
      Complete-Checkpoint 'uninstalled'
      $installing=Start-DeploymentTimer
      Add-AppxPackage -Path $signed -Volume $installVolume[0] -ForceApplicationShutdown -ForceUpdateFromAnyVersion
    }
    $installTime=Stop-DeploymentTimer $installing
  }
  if($BuildMode -eq 'Prod'){
  $registered=@(Get-AppxPackage -Name $identity)
  if ($registered.Count -ne 1 -or $registered[0].Version.ToString() -cne $Version) {throw 'Installed registration mismatch.'}
  $archive=[IO.Compression.ZipFile]::OpenRead($signed)
  try {
    $stream=$archive.GetEntry('AppxSignature.p7x').Open();$sha=[Security.Cryptography.SHA256]::Create()
    try {$expectedSignature=[BitConverter]::ToString($sha.ComputeHash($stream)).Replace('-','').ToLowerInvariant()}
    finally {$sha.Dispose();$stream.Dispose()}
  } finally {$archive.Dispose()}
  if ((Hash (Join-Path $registered[0].InstallLocation 'AppxSignature.p7x')) -cne $expectedSignature) {throw 'Windows retained different same-version package bytes.'}
  $receipt.installedSignature=$expectedSignature
  Complete-Checkpoint 'installed' $installTime
  if(!$ExpressLocalUpdate){
  $binding=Get-DeploymentPath $Output 'installed-binding.json';$uiOutput=Join-Path $Output ('acceptance-'+[Guid]::NewGuid().ToString('N'))
  # Isolated credential/profile state needs the same private NTFS DACL as native
  # continuity state. Inherited workspace writers are not valid test inputs.
  $privateOwner=Join-Path $Repository 'apps\desktop\scripts\native-package-update.ps1'
  $privateState=". '"+$privateOwner.Replace("'","''")+"'; `$sid=[Security.Principal.WindowsIdentity]::GetCurrent().User.Value; "
  foreach($directory in @($uiOutput,(Join-Path $uiOutput 'hermes-home'),(Join-Path $uiOutput 'userdata'))){
    $privateState+="New-NativeUpdateJournalDirectory '"+$directory.Replace("'","''")+"' `$sid; "
  }
  Run (Join-Path $env:WINDIR 'System32\WindowsPowerShell\v1.0\powershell.exe') @('-NoProfile','-NonInteractive','-EncodedCommand',[Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($privateState)))
  Save-Json @{version=([Version]$Version).ToString(3);sourceCommit=$SourceCommit;artifactSha256=$hash;
    executable=(Join-Path $registered[0].InstallLocation 'app\Semantier Agent.exe');output=$uiOutput;
    playwright=(Join-Path $AcceptanceNodeModules '@playwright\test')} $binding
  $harnessPath=Join-Path $PSScriptRoot 'releases/accept-installed.cjs'
  Report-Status 'Opening Electron and testing a real PTY command; backend startup can take several minutes.'
  Run $Node @($harnessPath,$binding)
  $ui=Get-Content -LiteralPath (Join-Path $uiOutput 'acceptance.json') -Raw | ConvertFrom-Json
  if ($ui.result -cne 'WINDOW_PTY_PASS' -or $ui.binding.artifactSha256 -cne $hash) {throw 'Installed UI/PTY evidence mismatch.'}
  $receipt.uiReceipt=Join-Path $uiOutput 'acceptance.json'
  }
  if($LocalProfileBackup){Assert-LocalProfileSource}
  foreach ($file in $profileFiles) {
    if($file.relative -match '\.(db|sqlite|sqlite3)$'){continue}
    if (!(Test-Path -LiteralPath (Join-Path $UserProfile $file.relative) -PathType Leaf)) {throw "User profile file missing: $($file.relative)"}
  }
  if($BuildMode -eq 'Prod' -and (Test-Path -LiteralPath $backup)){Preserve-Databases 'verify'}
  $receipt.localAcceptance=if($ExpressLocalUpdate){'INSTALLED_SIGNATURE_VERIFIED_UI_NOT_RUN'}else{'LOCAL_SIGNED_MSIX_ELECTRON_PTY_PASS'}
  $receipt.profileBackup=$backup
  Report-Status $receipt.localAcceptance
  Save-Json $receipt (Get-DeploymentPath $Output 'result.json')
  Complete-Checkpoint 'local'
  } else {
    $receipt.localAcceptance='SKIPPED_BETA';Complete-Checkpoint 'installed' $installTime;Complete-Checkpoint 'local'
  }
  } elseif($BuildMode -eq 'Prod') {
    $registered=@(Get-AppxPackage -Name $identity)
    if($registered.Count -ne 1 -or $registered[0].Version.ToString() -cne $Version -or
      (Hash (Join-Path $registered[0].InstallLocation 'AppxSignature.p7x')) -cne $receipt.installedSignature){throw 'Installed package changed since local acceptance; start a new run.'}
    if(!$ExpressLocalUpdate){
    $ui=Get-Content -LiteralPath $receipt.uiReceipt -Raw | ConvertFrom-Json
    if($ui.result -cne 'WINDOW_PTY_PASS' -or $ui.binding.artifactSha256 -cne $hash){throw 'Checkpoint local acceptance mismatch.'}
    }
    Report-Status ('Reusing local installation: '+$receipt.localAcceptance)
  }
  if ($LocalOnly) {
    $receipt.h3='NOT_RUN_LOCAL_ONLY'
    $receipt.publicReadback='NOT_RUN_LOCAL_ONLY'
    $receipt.result=if($BuildMode -eq 'Beta'){'BETA_INSTALLED_UNVERIFIED_NOT_PUBLISHED'}elseif($ExpressLocalUpdate){'EXPRESS_LOCAL_INSTALLED_NOT_PUBLISHED'}else{'LOCAL_PASS_NOT_PUBLISHED'}
    return
  }

  . (Join-Path $PSScriptRoot 'deploy-ecs-channel1.ps1')
  # OSS bytes are staged separately; the channel commits a complete immutable closure last.
  $remoteMsix="$RemoteRoot/releases/SemantierAgent.msix"
  $remoteProof=Get-Channel1ProofCommand -Root $RemoteRoot -PackageSha256 $hash -Build $BuildId
  $posixParent=$RemoteRoot.Substring(0,$RemoteRoot.LastIndexOf('/'))
  $stage="$posixParent/.semantier-stage-$([Guid]::NewGuid().ToString('N'))"
  if($receipt.Contains('remoteStage')) {$stage=[string]$receipt.remoteStage}
  if($stage -cnotmatch ('^'+[Regex]::Escape($posixParent)+'/\.semantier-stage-[a-f0-9]{32}$')) {throw 'Invalid saved staging path.'}
  if($script:checkpoints.ContainsKey('published')) {
    if($BuildMode -eq 'Prod'){$null=Ssh $remoteProof}
    Report-Status 'Remote published hashes still match; skipping upload and activation.'
  } else {
  $msixSize=(Get-Item -LiteralPath $signed).Length
  # Compute the POSIX parent in PowerShell without Windows Split-Path (which uses backslashes).
  Report-Status 'Checking retained references and bounded ECS capacity recovery.'
  $receipt.capacityRecovery=Get-EcsCapacityRecovery -Stage $stage -Size $(if($OssSetupQualification){4MB}else{$msixSize})
  Save-Json $receipt (Get-DeploymentPath $Output 'result.json')
  if($receipt.capacityRecovery.result -cne 'CAPACITY_READY'){
    $receipt.result='BLOCKED_WITH_EXACT_CAUSE'
    throw ('Insufficient safe ECS capacity after bounded recovery: '+($receipt.capacityRecovery | ConvertTo-Json -Compress -Depth 8))
  }
  $receipt.remoteStage=$stage
  Complete-Checkpoint 'upload-prepared'
  Report-Status 'Publishing verified immutable bytes and committing current channel metadata atomically.'
  if($OssCacheOnlyRecovery -and !$script:checkpoints.ContainsKey('oss-setup-qualified')){Confirm-OssCachedDownload $signed (Get-DeploymentPath $Output 'channel1-metadata.json') $priorOutcome}
  $receipt.publication=Publish-Channel1Artifacts -Signed $signed -Root $RemoteRoot -Stage $stage -PackageSha256 $hash -Metadata (Get-DeploymentPath $Output 'channel1-metadata.json')
  Save-Json $receipt (Get-DeploymentPath $Output 'result.json')
  Complete-Checkpoint 'published'
  }
  if($BuildMode -eq 'Beta'){
    $receipt.result='BETA_PUBLISHED_UNVERIFIED';$receipt.h3='SKIPPED_BETA';$receipt.publicReadback='SKIPPED_BETA';$receipt.cleanup='SKIPPED_BETA';Complete-Checkpoint 'finished';return
  }
  $null=Ssh $remoteProof
  if($NativeUpdateFrom){
    $receipt.result='OSS_PUBLISHED_SETUP_VERIFIED_NATIVE_NOT_RUN'
    $receipt.localAcceptance='NOT_RUN_BEFORE_PUBLICATION'
    Save-Json $receipt (Get-DeploymentPath $Output 'result.json')
    $metadata=Get-Content -LiteralPath (Get-DeploymentPath $Output 'channel1-metadata.json') -Raw | ConvertFrom-Json
    $receipt.nativePublicAfterPointer=Test-NativePublic $metadata.manifest $signed -Active
    if((Hash $Msix) -cne $(if($ResumeSigned){$script:resumeInputSha256}else{$ExpectedInputSha256}) -or (Hash $signed) -cne $hash){throw 'Local package changed during publication.'}
    $receipt.publicationVerification='PASS'
    $receipt.h3='CLOUD_METADATA_H2_H3_PASS_OSS_HTTPS_RANGE_PASS'
    $receipt.publicReadback='OSS bounded Range bytes and retained single Setup full download match signed package; cloud metadata closure verified'
    $receipt.nativeAcceptance='NOT_RUN_OWNER_MANUAL'
    $receipt.publicationStage='OSS_PUBLISHED_SETUP_VERIFIED_NATIVE_NOT_RUN'
    if($ForwardOnly){
      $receipt.cleanup='NOT_RUN_FORWARD_ONLY'
      Complete-Checkpoint 'finished'
      return
    }
    # Once old bytes may be retired, cleanup failure must preserve the verified head.
    Save-Json $receipt (Get-DeploymentPath $Output 'result.json')
    try {
      $receipt.ossRetention=Invoke-OssByteOperation 'retention' $signed (Get-DeploymentPath $Output 'channel1-metadata.json') (Get-DeploymentPath $Output 'oss-retention.json')
      $receipt.cleanup='OSS_ONE_ACTIVE_MSIX_AND_SETUP_ECS_RECOVERY_RETAINED_PENDING_CUTOVER'
      Complete-Checkpoint 'oss-retention'
    } catch {
      $receipt.result='OSS_PUBLISHED_RETENTION_PENDING';$receipt.retentionError=$_.Exception.Message
      $receipt.cleanup='PENDING_VERIFIED_ACTIVE_HEAD_PRESERVED'
      Save-Json $receipt (Get-DeploymentPath $Output 'result.json')
      Report-Status ('Verified release retained; OSS cleanup pending: '+$_.Exception.Message)
      return
    }
    $receipt.installedVersion=(Get-AppxPackage -Name $identity).Version.ToString()
    Complete-Checkpoint 'finished'
    return
  }
  Report-Status 'Verifying public H3 status and package size with HEAD; no package body download.'
  Test-PublicMsix
  $receipt.h3='PUBLIC_H3_HEAD_STATUS_SIZE_PASS'
  $receipt.publicReadback='LIGHTWEIGHT_HEAD_ONLY; full public content hash NOT verified; ECS disk SHA256 matches local signed MSIX'
  if($VerifyPublicDownload) {
    if(!$script:checkpoints.ContainsKey('public-readback')) {
      Report-Status 'Explicit full public download requested; this incurs ECS outbound traffic.'
      Test-PublicMsix -FullDownload
      Complete-Checkpoint 'public-readback'
    }
    $receipt.publicReadback='FULL_MSIX_H3_DOWNLOAD_MATCHES_LOCAL_SIGNED_SHA256'
  }
  Save-Json $receipt (Get-DeploymentPath $Output 'result.json')

  if (!$SkipOldCleanup) {
    Report-Status 'Retiring expired inactive ECS upload stages after verified publication.'
    $receipt.expiredUploads=Ssh (Get-ExpiredEcsUploadCleanup -Root $posixParent -CurrentStage $stage)
    Complete-Checkpoint 'expired-uploads'
  }

  # Cleanup is permitted only after the deployed CN Landing stops depending on
  # legacy catalog.json. Check the ACTUAL production page with a browser.
  # Failed/missing Playwright or an old Landing => retain old catalog/packages.
  $landingReady=$false
  if (!$SkipOldCleanup) {
    $landingProbe=Join-Path $PSScriptRoot 'releases/verify-live-landing.cjs'
    $landingEvidence=Get-DeploymentPath $Output 'landing-cutover.json'
    try {
      Report-Status 'Checking both live Landing hosts before cleanup.'
      Run $Node @($landingProbe,$AcceptanceNodeModules,$landingEvidence)
      $landingProof=Get-Content -LiteralPath $landingEvidence -Raw | ConvertFrom-Json
      if ($landingProof.result -cne 'LIVE_LANDING_FIXED_SETUP_PASS' -or $landingProof.observations.Count -ne 2) {
        throw 'Landing browser evidence incomplete.'
      }
      $landingReady=$true
      $receipt.landingCutover='LIVE_CN_LANDING_CUTOVER_VERIFIED'
    } catch {
      $receipt.landingCutover='NOT_VERIFIED: '+$_.Exception.Message
      $receipt.cleanup='DEFERRED_LANDING_CUTOVER_REQUIRED'
      Write-Warning 'MSIX is published and hash verified; legacy cleanup deferred because live Landing is not yet verified on the fixed Setup link.'
    }
    Save-Json $receipt (Get-DeploymentPath $Output 'result.json')
  }
  if (!$SkipOldCleanup -and $landingReady -and !$script:checkpoints.ContainsKey('cleanup')) {
    # No more version-specific installer/MSIX publication. Keep ALL old Setup
    # EXEs because existing Landing copies may still link to them. Remove ONLY
    # old Semantier release-package formats, never publisher state or R2.
    $cleanup=Get-Channel1CleanupCommand -Root $RemoteRoot -Build $BuildId
    Report-Status 'Removing obsolete ECS packages and legacy discovery files.'
    $receipt.cleanup=Ssh $cleanup
    Complete-Checkpoint 'cleanup'
  } elseif ($SkipOldCleanup) {
    $receipt.cleanup='SKIPPED_BY_REQUEST'
  }
  if ((Hash $Msix) -cne $(if($ResumeSigned){$script:resumeInputSha256}else{$ExpectedInputSha256}) -or (Hash $signed) -cne $hash) {
    throw 'Local package changed during publication.'
  }
  $receipt.result=if ($landingReady) { 'MSIX_PUBLISHED_VERIFIED_LANDING_CUTOVER_PASS' } else { 'MSIX_PUBLISHED_VERIFIED_CLEANUP_DEFERRED' }
  if($SkipLocalInstall){$receipt.result='MSIX_PUBLISHED_VERIFIED_NO_LOCAL_INSTALL'}
  if($landingReady -and !$SkipOldCleanup){Complete-Checkpoint 'finished'}
} catch {
  if($ForwardOnly -and $script:checkpoints.ContainsKey('published')){
    $receipt.result='OSS_FORWARD_PUBLIC_READBACK_PENDING'
  }elseif($receipt.result -cne 'BLOCKED_WITH_EXACT_CAUSE'){$receipt.result='FAIL'}
  $receipt.error=$_.Exception.Message
  if($NativeUpdateFrom -and !$ForwardOnly -and $receipt.Contains('nativeRecovery')){
    try {
      $receipt.pointerRollback=Ssh "python3 -B '$($receipt.nativeRecovery)/channel1.py' rollback --root '$RemoteRoot' --recovery '$($receipt.nativeRecovery)'"
    } catch {$receipt.pointerRollback='STOP: '+$_.Exception.Message}
    $receipt.osDowngrade='NOT_ATTEMPTED';$receipt.recovery='Preserve installed package and user data; pointer rollback only restores availability to future clients.'
  }
  Report-Status ('FAILED: '+$_.Exception.Message)
  throw
} finally {
  $receipt.finishedAt=[DateTime]::UtcNow.ToString('o')
  if($receipt.result -like 'MSIX_PUBLISHED_VERIFIED_*'){
    try{$receipt.tempCleanup=Remove-OlderDeploymentRuns $Output $Version}
    catch{$receipt.tempCleanup=@{error=$_.Exception.Message};Report-Status ('Local temporary-run cleanup deferred: '+$_.Exception.Message)}
  }
  Save-Json $receipt (Get-DeploymentPath $Output 'result.json')
  Report-Status ('Finished: '+$receipt.result)
  [IO.File]::WriteAllText((Get-DeploymentPath $Output 'release-note.md'),
    "Result: $($receipt.result)`nVersion: $Version`nSource: $SourceCommit`nSigned MSIX: $($receipt.signedMsix)`nSHA-256: $($receipt.sha256)`nPublic MSIX: https://assets.semantier.cn/releases/channel-builds/$BuildId/SemantierAgent.msix`nFixed Setup: https://assets.semantier.cn/releases/installers/semantier-setup-ch1.exe`nLocal acceptance: $($receipt.localAcceptance)`nPublication: $($receipt.publication)`nH3: $($receipt.h3)`nPublic readback: $($receipt.publicReadback)`nLanding cutover: $($receipt.landingCutover)`nCleanup: $($receipt.cleanup)`nCH2: unchanged`n",$utf8)
  Write-Host "Result and evidence: $Output"
  $receipt | ConvertTo-Json -Depth 20 -Compress
}

} catch {
  if($script:sourceOwner -or ($NativeUpdateFrom -and !$WhatIfPreference)){
    Initialize-DeploymentDirectory $Output
    $failurePath=Get-DeploymentPath $Output 'result.json'
    if(Test-Path -LiteralPath $failurePath){
      # Never modify or backfill an invalid receipt, even in the cleanup path.
      $script:preserveResult=$true
      Assert-LocalPreparationHistory -Archive
      $failure=Get-Content -LiteralPath $failurePath -Raw | ConvertFrom-Json
    } else {
      $failure=[pscustomobject]@{commit=$Commit;binding=$script:SourceBinding;signing='NOT_RUN';installation='NOT_RUN';publication='NOT_RUN'}
    }
    $failure | Add-Member -NotePropertyName result -NotePropertyValue $(if($failure.PSObject.Properties['capacityRecovery'] -and $failure.capacityRecovery.result -ceq 'BLOCKED_INSUFFICIENT_CAPACITY'){'BLOCKED_WITH_EXACT_CAUSE'}elseif($NativeUpdateFrom){'STOP'}else{'FAIL'}) -Force
    $failure | Add-Member -NotePropertyName error -NotePropertyValue $_.Exception.Message -Force
    if($script:nativePreflight){$failure | Add-Member -NotePropertyName nativePreflight -NotePropertyValue $script:nativePreflight -Force}
    Save-Json $failure $failurePath
    $script:preserveResult=$false
  }
  throw
} finally {
  if($script:ossSession){Stop-OssSession}
  try {
    if($script:sourceLease -and $script:sourceOwner){
      $cleanup=Remove-OwnedBuildSource
      Write-RunEvent @{type='source-cleanup';source=$BuildSource;result=$cleanup;at=[DateTime]::UtcNow.ToString('o')}
      $resultPath=Get-DeploymentPath $Output 'result.json'
      if(!$script:preserveResult -and (Test-Path -LiteralPath $resultPath)){
        $result=Get-Content -LiteralPath $resultPath -Raw | ConvertFrom-Json
        $result | Add-Member -NotePropertyName sourceCleanup -NotePropertyValue $cleanup -Force
        Save-Json $result $resultPath
        [IO.File]::AppendAllText((Get-DeploymentPath $Output 'release-note.md'),"Result: $($result.result)`nApplication commit: $Commit`nSource cleanup: $cleanup`n",$utf8)
      }
    }
  } finally {
    if($script:retainedLease){$script:retainedLease.Dispose();$script:retainedLease=$null}
    if($script:sourceLease){$script:sourceLease.Dispose();$script:sourceLease=$null}
    foreach($name in $script:releaseEnvironment.Keys){
      if($null -eq $script:releaseEnvironment[$name]){[Environment]::SetEnvironmentVariable($name,[NullString]::Value,'Process')}
      else{[Environment]::SetEnvironmentVariable($name,$script:releaseEnvironment[$name],'Process')}
    }
  }
}
