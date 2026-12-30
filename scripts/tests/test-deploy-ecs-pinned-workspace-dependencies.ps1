param(
  [string]$Operator=(Join-Path $PSScriptRoot '../deploy-ecs.ps1'),
  [string]$Node=(Get-Command node.exe -ErrorAction Stop).Source
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
$ast=[Management.Automation.Language.Parser]::ParseFile($Operator,[ref]$null,[ref]$null)
foreach($name in @('Assert-NoReparseAncestor','Initialize-PinnedWorkspaceAgentDependencies','Initialize-PinnedWorkspaceRenderer','Initialize-CommitInputs')){
  $fn=$ast.Find({param($n) $n -is [Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -ceq $name},$true)
  if($fn){. ([scriptblock]::Create($fn.Extent.Text))}
}
function Require([bool]$Ok,[string]$Message){if(!$Ok){throw $Message}}
function Git([string[]]$Arguments){
  $out=& git.exe @Arguments
  if($LASTEXITCODE -ne 0){throw 'Fixture Git failed'}
  $out
}
function Initialize-BuildPreflight([switch]$NativeOnly){$script:preflightPassed=$true}
function Run([string]$Exe,[string[]]$Arguments){
  Require $script:preflightPassed 'Locked dependency install before native toolchain preflight'
  $script:calls+=,@($Arguments)
  & $Exe @Arguments
  if($LASTEXITCODE -ne 0){throw 'Dependency command failed'}
}
function New-Repo([string]$Path){
  $null=[IO.Directory]::CreateDirectory($Path)
  Git @('-C',$Path,'init','-q')
}
function Commit-Fixture([string]$Path){
  Git @('-C',$Path,'add','--all')
  Git @('-C',$Path,'-c','user.name=Fixture','-c','user.email=fixture@example.invalid','-c','commit.gpgsign=false','commit','-qm','Fixture')
  Git @('-C',$Path,'rev-parse','HEAD')
}
function Put([string]$Path,[string]$Text){
  $null=[IO.Directory]::CreateDirectory((Split-Path -Parent $Path))
  [IO.File]::WriteAllText($Path,$Text)
}
function Must-Refuse([scriptblock]$Action,[string]$Message){
  $refused=$false
  try{& $Action}catch{$refused=$true}
  Require $refused $Message
}
$root=Join-Path ([IO.Path]::GetTempPath()) ('pinned-workspace-deps-'+[guid]::NewGuid().ToString('N'))
$BuildCache=Join-Path $root 'cache'
$npm=Join-Path $BuildCache 'tools/npm-12.0.2-win32-x64/node_modules/npm'
$npmCli=Join-Path $npm 'bin/npm-cli.js'
$npmManifest=Join-Path $npm 'package.json'
$priorNpm=$env:NPM_EXECPATH
$RuntimeRoot=Join-Path $root 'runtime'
$agent=Join-Path $RuntimeRoot 'hermes-agent'
$workspace=Join-Path $RuntimeRoot 'hermes-workspace'
$source=Join-Path $root 'run/source'
$sibling=Join-Path $root 'run/hermes-workspace'
$importer=Join-Path $agent 'apps/desktop/src/components/asimov/asimov-allocated-rail.tsx'
$driver=Join-Path $agent 'scripts/build/node-deps.mjs'
$module=Join-Path $agent 'node_modules/@phosphor-icons/react/package.json'
$script:calls=@();$script:preflightPassed=$true
try{
  New-Repo $RuntimeRoot
  New-Repo $agent
  Put (Join-Path $agent 'pm/lock.json') '{"packages":{"npm":{"version":"12.0.2"}}}'
  Put $npmManifest '{"version":"12.0.2"}'
  Put $npmCli 'throw new Error("fixture must not contact a registry")'
  $env:NPM_EXECPATH=Join-Path $root 'unrelated/npm-cli.js'
  Put $importer 'export {};'
  Put (Join-Path $agent '.gitignore') "node_modules/"
  # npm/registry are the external boundary. A tiny installer verifies arguments
  # and creates only the package used by the actual Node resolution check.
  Put $driver @"
import assert from 'node:assert/strict';
import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
const [flag, source, reuse, ...selected] = process.argv.slice(2);
assert.equal(process.env.NPM_EXECPATH.replaceAll('\\', '/'), '$($npmCli.Replace('\','/'))');
assert.equal(flag, '--source');
assert.equal(source.replaceAll('\\', '/'), '$($agent.Replace('\','/'))');
assert.equal(reuse, '--reuse');
assert.deepEqual(selected, ['--workspace','apps/desktop','--workspace','ui-tui','--workspace','web']);
const dir = join(source, 'node_modules/@phosphor-icons/react');
mkdirSync(dir, {recursive:true});
writeFileSync(join(dir,'package.json'), JSON.stringify({name:'@phosphor-icons/react',main:'index.js'}));
writeFileSync(join(dir,'index.js'), 'module.exports = {};');
"@
  $agentSha=Commit-Fixture $agent
  New-Repo $workspace
  foreach($file in @('src/screens/operations-workbench/native-operations-read-view.tsx','src/screens/source-evidence/office-document-renderer-slot.tsx','scripts/pdf-renderer-assets.mjs')){
    Put (Join-Path $workspace $file) '// fixture'
  }
  Put (Join-Path $workspace '.gitignore') 'node_modules/'
  $workspaceSha=Commit-Fixture $workspace
  $null=[IO.Directory]::CreateDirectory((Join-Path $workspace 'node_modules'))
  Put (Join-Path $RuntimeRoot '.gitignore') '/hermes-agent/'
  Git @('-C',$RuntimeRoot,'add','--force','hermes-workspace')
  Git @('-C',$RuntimeRoot,'update-index','--add','--cacheinfo',"160000,$agentSha,hermes-agent")
  Git @('-C',$RuntimeRoot,'add','.gitignore')
  Git @('-C',$RuntimeRoot,'-c','user.name=Fixture','-c','user.email=fixture@example.invalid','-c','commit.gpgsign=false','commit','-qm','Pinned parents')
  $script:SourceBinding=[ordered]@{runtimeHead=(Git @('-C',$RuntimeRoot,'rev-parse','HEAD'));hermesGitlink=$agentSha}
  $null=[IO.Directory]::CreateDirectory($source)
  Require (!(Test-Path $module)) 'Cold fixture accidentally has Agent dependencies'
  $WhatIfPreference=$true
  Initialize-PinnedWorkspaceRenderer $source
  Require ($script:calls.Count -eq 0 -and !(Test-Path $sibling)) 'WhatIf mutated source or dependencies'
  $WhatIfPreference=$false
  $script:SourceBinding['workspaceGitlink']='0'*40
  $staleRejected=$false
  try {Initialize-PinnedWorkspaceRenderer $source} catch {$staleRejected=$_.Exception.Message -like '*pinned Workspace*'}
  Require ($staleRejected -and !(Test-Path $sibling)) 'Stale Workspace pin accepted'
  $script:SourceBinding.workspaceGitlink=$workspaceSha
  Initialize-PinnedWorkspaceRenderer $source
  $Commit=$agentSha;$PublicBase='https://example.invalid';$BuildMode='Prod'
  $request=Join-Path $root 'channel-request.json';$prepared=Join-Path $root 'prepared.json'
  Put $request (@{commit=$Commit;version='0.0.1';publicBase=$PublicBase}|ConvertTo-Json)
  Put $prepared '{}'
  $record=[pscustomobject]@{source=$source;request=$request;prepared=$prepared;version='0.0.1'}
  $script:preflightPassed=$false
  Initialize-CommitInputs $record $null
  Require (Test-Path $module -PathType Leaf) 'Cold canonical Agent dependency installation missing'
  Require ((Get-Item -LiteralPath $sibling).LinkType -ceq 'Junction') 'Exact Workspace junction missing'
  Require ($env:NPM_EXECPATH -ceq (Join-Path $root 'unrelated/npm-cli.js')) 'Preparation leaked the pinned npm override'
  Put $npmManifest '{"version":"11.19.0"}'
  Must-Refuse {Initialize-PinnedWorkspaceAgentDependencies} 'Wrong npm cache was accepted'
  Put $npmManifest '{"version":"12.0.2"}'
  Require ($script:calls.Count -eq 2) 'Expected locked dependency command and real resolution probe'
  Require ($script:calls[0][2] -ceq $agent -and $script:calls[0][2] -cne $source) 'Dependency source not real pinned sibling'
  Require (!(Test-Path (Join-Path $source 'node_modules'))) 'Wrong transient dependency destination'
  $script:calls=@()
  $WhatIfPreference=$true
  Initialize-PinnedWorkspaceAgentDependencies
  Require ($script:calls.Count -eq 0) 'WhatIf ran dependency commands'
  $WhatIfPreference=$false
  $script:SourceBinding.hermesGitlink='a'*40
  Must-Refuse {Initialize-PinnedWorkspaceAgentDependencies} 'Wrong Agent pin accepted'
  Require ($script:calls.Count -eq 0) 'Wrong pin installed dependencies'
  $script:SourceBinding.hermesGitlink=$agentSha
  Put $importer 'modified: deliberately dirty'
  Must-Refuse {Initialize-PinnedWorkspaceAgentDependencies} 'Dirty Agent source accepted'
  Require ($script:calls.Count -eq 0) 'Dirty source installed dependencies'
  Git @('-C',$agent,'restore','--',$importer)
  Write-Output 'PASS: cold canonical sibling dependencies, actual Node resolution, pin and dirty refusal, WhatIf, and true Workspace junction'
}finally{
  $env:NPM_EXECPATH=$priorNpm
  if(Test-Path -LiteralPath $sibling){$item=Get-Item -LiteralPath $sibling -Force;if($item.LinkType -ceq 'Junction'){[IO.Directory]::Delete($sibling,$false)}}
  if(Test-Path -LiteralPath $root){
    $resolved=(Resolve-Path -LiteralPath $root).ProviderPath
    if($resolved -ceq [IO.Path]::GetFullPath($root) -and (Split-Path -Leaf $resolved) -cmatch '^pinned-workspace-deps-[a-f0-9]{32}$'){Remove-Item -LiteralPath $resolved -Recurse -Force}
  }
}