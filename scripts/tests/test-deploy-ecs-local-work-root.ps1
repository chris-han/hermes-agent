#Requires -Version 7.6
# Native path-only controls; no version reservation, package build, signer or user profile.
param([string]$Operator=(Join-Path $PSScriptRoot '../deploy-ecs.ps1'))
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
if(!$IsWindows){throw 'Native fixed-drive semantics require Windows.'}
$errors=$null
$ast=[Management.Automation.Language.Parser]::ParseFile($Operator,[ref]$null,[ref]$errors)
if($errors){throw ($errors|Out-String)}
$names=@('Assert-LocalWindowsPath','Assert-NoReparseAncestor','Get-CommitBuildWorkRoot',
  'Get-ReleaseDirectoryVersion','Test-DeploymentDirectoryName','Get-RetainedSourcePath','Set-RunBuildSource')
foreach($fn in $ast.FindAll({param($n)$n -is [Management.Automation.Language.FunctionDefinitionAst]},$true)){
  if($fn.Name -in $names){. ([scriptblock]::Create($fn.Extent.Text))}
}
function Require([bool]$Condition,[string]$Message){if(!$Condition){throw $Message}}
function Reject([scriptblock]$Action,[string]$Message){$rejected=$false;try{& $Action}catch{$rejected=$true};Require $rejected $Message}
$fixture=Join-Path ([IO.Path]::GetTempPath()) ('semantier-local-work-root-'+[guid]::NewGuid().ToString('N'))
$work=Join-Path $fixture 'work'
$aliasParent=Join-Path $fixture 'alias'
$aliasWork=Join-Path $aliasParent 'work'
New-Item -ItemType Directory -Path $work,$aliasParent -Force|Out-Null
$Repository=Join-Path $fixture 'repository';$BuildCache=Join-Path $fixture 'cache'
$VersionState=Join-Path $fixture 'ledger.json';$SetupExe=Join-Path $fixture 'setup.exe'
$UserProfile='';$CredentialsEnv='';$AcceptanceNodeModules='';$BuildPython='';$Node='';$SignTool=''
$runName='ecs-deploy-20990101-000000-12345678'
try {
  $LocalBuildWorkRoot='';$Output=Join-Path 'D:\repo\deliverables\work' $runName;$BuildSource=''
  Set-RunBuildSource -Reuse
  Require ($BuildSource -ieq 'D:\repo\deliverables\work\desktop-native-x64\source') 'Default D root changed'
  $LocalBuildWorkRoot=$work;$Output=Join-Path $work $runName;$BuildSource=''
  Set-RunBuildSource -Reuse
  Require ($BuildSource -ieq (Join-Path $work 'desktop-native-x64\source')) 'Alternate retained stage differs'
  Require (!(Test-Path -LiteralPath $BuildSource)) 'Path-only validation created a stage'
  $BuildSource='';Set-RunBuildSource
  Require ($BuildSource -ieq (Join-Path $Output 'source')) 'Alternate isolated stage differs'
  $BuildSource='';$Output=Join-Path 'D:\repo\deliverables\work' $runName
  Reject {Set-RunBuildSource} 'Different root accepted'
  $Output=$work;Reject {Set-RunBuildSource} 'Work root accepted as a run'
  $Output=Join-Path $work $runName;$BuildSource=Join-Path $work 'different\source'
  Reject {Set-RunBuildSource} 'Unowned source accepted'
  $BuildSource='';$saved=$BuildCache;$BuildCache=Join-Path $Output 'cache'
  Reject {Set-RunBuildSource} 'Protected cache nested in output accepted'
  $BuildCache=$saved;$LocalBuildWorkRoot=Join-Path $fixture 'missing\work'
  Reject {Set-RunBuildSource} 'Missing work root accepted'
  $LocalBuildWorkRoot=[IO.Path]::GetPathRoot($work)
  Reject {Set-RunBuildSource} 'Volume root accepted'
  New-Item -ItemType Junction -Path $aliasWork -Target $work|Out-Null
  $LocalBuildWorkRoot=$aliasWork;$Output=Join-Path $aliasWork $runName
  Reject {Set-RunBuildSource} 'Reparse work root accepted'
  Reject {& $Operator -LocalBuildWorkRoot $work -Output (Join-Path $work $runName) -Commit ('a'*40) -BuildMode Prod -WhatIf} 'Alternate root accepted without explicit LocalOnly'
  'LOCAL_BUILD_WORK_ROOT_CONTRACT_PASS'
} finally {
  # Only owned empty fixture directories and the separately created test junction.
  if(Test-Path -LiteralPath $aliasWork){
    if(!(Get-Item -LiteralPath $aliasWork -Force).LinkType){throw 'Fixture link changed; preserve'}
    Remove-Item -LiteralPath $aliasWork -Force
  }
  foreach($path in @($aliasParent,$work,$fixture)){
    if((Test-Path -LiteralPath $path) -and (Resolve-Path -LiteralPath $path).ProviderPath -ieq $path -and
       @(Get-ChildItem -LiteralPath $path -Force).Count -eq 0){Remove-Item -LiteralPath $path}
  }
}
