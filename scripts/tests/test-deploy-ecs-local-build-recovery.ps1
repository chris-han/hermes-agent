param([string]$Operator=(Join-Path $PSScriptRoot '../deploy-ecs.ps1'))
$ErrorActionPreference='Stop';Set-StrictMode -Version Latest
$utf8=[Text.UTF8Encoding]::new($false)
$script:statusClock=[Diagnostics.Stopwatch]::StartNew()
$errors=$null
$ast=[Management.Automation.Language.Parser]::ParseFile($Operator,[ref]$null,[ref]$errors)
if($errors){throw ($errors|Out-String)}
foreach($fn in $ast.FindAll({param($n)$n -is [Management.Automation.Language.FunctionDefinitionAst]},$true)){. ([scriptblock]::Create($fn.Extent.Text))}
function Require([bool]$Ok,[string]$Message){if(!$Ok){throw $Message}}
function Reject([scriptblock]$Action,[string]$Pattern='*'){
  $reason='';try{& $Action}catch{$reason=$_.Exception.Message}
  Require ($reason -and $reason -like $Pattern) ('Expected refusal '+$Pattern+'; got '+$reason)
}
$branch=$ast.Find({param($n)$n -is [Management.Automation.Language.IfStatementAst] -and
  $n.Extent.Text.StartsWith('if($saved) {') -and $n.Extent.Text.Contains('Older run source mismatch.')},$true)
$sign=$ast.Find({param($n)$n -is [Management.Automation.Language.IfStatementAst] -and
  $n.Extent.Text.StartsWith("if("+'$script:checkpoints.ContainsKey('+ "'signed')) {") -and
  $n.Extent.Text.Contains('Sign-Copy $Msix $signed')},$true)
Require ([bool]$branch -and [bool]$sign) 'Actual operator recovery and signing branches not found'
$recover=[scriptblock]::Create($branch.Extent.Text)
$signingPath=[scriptblock]::Create($sign.Extent.Text)
$root=Join-Path ([IO.Path]::GetTempPath()) ('local-build-recovery-'+[guid]::NewGuid().ToString('N'))
$null=[IO.Directory]::CreateDirectory($root)
$lease=$null
try {
  $Output=Join-Path $root 'run';$null=[IO.Directory]::CreateDirectory($Output)
  $BuildSource=Join-Path $Output 'source';$null=[IO.Directory]::CreateDirectory($BuildSource)
  $BuildCache=Join-Path $root 'cache';$null=[IO.Directory]::CreateDirectory($BuildCache)
  $Repository=Join-Path $root 'repo'
  $VersionState=Join-Path $root 'version.json'
  $Commit='a'*40;$SourceCommit=$Commit;$Version='0.0.219.0';$BuildId=$Version
  $ExpectedVersion='';$PublicBase='https://cloud.semantier.cn'
  $BuildMode='Prod';$LocalOnly=$true;$ExpressLocalUpdate=$false;$BuildOnly=$false
  $NativeUpdateFrom='';$NativePublishOnly=$false;$SkipLocalInstall=$false;$OssSetupQualification=$false
  $ResumeSigned=$false;$ForwardOnly=$false;$FirstChannel1Head=$false;$ToolingQualification='';$ToolingContinuation=''
  $script:qualifiedTooling=$null;$script:ExplicitBuildId=$true
  $script:SourceBinding=[ordered]@{repository=$Repository;toolingHermesHead=$Commit;runtimeHead=('b'*40);
    hermesGitlink=$Commit;workspaceGitlink=('c'*40)}
  $script:statusLog=Join-Path $Output 'checkpoints.jsonl'
  $lease=[IO.File]::Open((Join-Path $Output '.source.lock'),'OpenOrCreate','ReadWrite','None');$script:sourceLease=$lease
  $Msix=Join-Path $Output 'unsigned.msix';[IO.File]::WriteAllText($Msix,'fixture rebuilt unsigned bytes')
  $ExpectedInputSha256=Hash $Msix
  $request=Join-Path $Output 'channel-request.json';$prepared=Join-Path $Output 'desktop-job\prepared.json'
  # Exercise the original pre-reservation failure before introducing a build event.
  $paths=(Get-Command Initialize-ReleasePaths).Definition
  Require ($paths.Contains('workspaceGitlink')) 'Initial source binding lacks the Workspace gitlink'
  $calls=(Get-Command Build-CommitPackage).ScriptBlock.Ast.FindAll({
    param($n)$n -is [Management.Automation.Language.CommandAst]
  },$true)
  $early=$calls|Where-Object {$_.GetCommandName() -eq 'Assert-LocalPreparationHistory'}
  $prepare=$calls|Where-Object {$_.GetCommandName() -eq 'Initialize-LocalBuildSource'}
  $reserve=$calls|Where-Object {$_.GetCommandName() -eq 'Join-Path' -and $_.Extent.Text.Contains('next-windows-build-version.ps1')}
  Require ($early -and $prepare -and $reserve -and $early.Extent.StartOffset -lt $prepare.Extent.StartOffset -and
    $early.Extent.StartOffset -lt $reserve.Extent.StartOffset) 'Historical evidence is checked too late'
  $wpre=$calls|Where-Object {$_.GetCommandName() -eq 'Initialize-PinnedWorkspaceRenderer'}
  $pty=$calls|Where-Object {$_.GetCommandName() -eq 'Run' -and $_.Extent.Text.Contains('accept-installed.test.cjs')}
  $hostInputs=$calls|Where-Object {$_.GetCommandName() -eq 'Run' -and $_.Extent.Text.Contains('windows_host.py') -and $_.Extent.Text.Contains('--inputs')}
  foreach($check in @($pty,$hostInputs)){
      Require ($check -and $wpre -and $check.Extent.StartOffset -gt $wpre.Extent.StartOffset -and
          $check.Extent.StartOffset -lt $reserve.Extent.StartOffset) 'Full package inputs or installed PTY test missed pre-reservation checks'
  }
  $final=(Get-Command Assert-MsixPinnedWorkspaceRenderer).Definition
  Require ($final.Contains('windows_host.py') -and $final.Contains('--package')) 'No final Windows host package check'
  $earlyReceipt=[ordered]@{result='FAIL';commit=$Commit;binding=$script:SourceBinding;signing='NOT_RUN';installation='NOT_RUN';
    publication='NOT_RUN';error='fixture before reservation'}
  $earlyPath=Join-Path $Output 'result.json'
  $earlyJson=[Environment]::NewLine+($earlyReceipt|ConvertTo-Json -Depth 8)+[Environment]::NewLine
  $incomplete=$earlyJson|ConvertFrom-Json
  $incomplete.binding.PSObject.Properties.Remove('workspaceGitlink')
  [IO.File]::WriteAllText($earlyPath,($incomplete|ConvertTo-Json -Depth 8),$utf8)
  $missingHash=Hash $earlyPath
  Reject {Assert-LocalPreparationHistory} '*workspaceGitlink*'
  Require ((Hash $earlyPath) -ceq $missingHash -and !(Test-Path $statusLog)) 'Incomplete historical receipt was rewritten'
  [IO.File]::WriteAllText($earlyPath,$earlyJson,$utf8)
  $earlyHash=Hash $earlyPath
  Assert-LocalPreparationHistory
  Require (!(Test-Path $statusLog)) 'Preflight wrote a release checkpoint'
  Assert-LocalPreparationHistory -Archive
  $firstJournal=[IO.File]::ReadAllBytes($statusLog)
  $recorded=Get-Content -LiteralPath $statusLog -Raw|ConvertFrom-Json
  Require ($recorded.type -ceq 'local-previous-receipt' -and $recorded.receiptSha256 -ceq $earlyHash -and
    $recorded.receiptBase64 -ceq [Convert]::ToBase64String($utf8.GetBytes($earlyJson))) 'Exact pre-reservation receipt lost'
  Assert-LocalPreparationHistory -Archive
  Require ((Hash $earlyPath) -ceq $earlyHash -and [IO.File]::ReadAllBytes($statusLog).Length -eq $firstJournal.Length) 'Duplicate archive changed evidence'
  $recorded.receiptBase64=[Convert]::ToBase64String($utf8.GetBytes('{}'))
  [IO.File]::WriteAllText($statusLog,($recorded|ConvertTo-Json -Compress),$utf8)
  Reject {Assert-LocalPreparationHistory -Archive} '*history*'
  [IO.File]::WriteAllBytes($statusLog,$firstJournal)
  [IO.File]::AppendAllText($statusLog,'{"type":"local-previous-receipt","receiptSha256":',$utf8)
  Reject {Assert-LocalPreparationHistory} '*history*'
  [IO.File]::WriteAllBytes($statusLog,$firstJournal)
  $stale=$earlyJson|ConvertFrom-Json
  $stale.binding.workspaceGitlink='1'*40
  [IO.File]::WriteAllText($earlyPath,($stale|ConvertTo-Json -Depth 8),$utf8)
  Reject {Assert-LocalPreparationHistory} '*workspaceGitlink*'
  [IO.File]::WriteAllText($earlyPath,$earlyJson,$utf8)
  $staleBytes=$utf8.GetBytes(($stale|ConvertTo-Json -Depth 8))
  $recorded.receiptBase64=[Convert]::ToBase64String($staleBytes)
  $recorded.receiptSha256=[Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($staleBytes)).ToLowerInvariant()
  [IO.File]::WriteAllText($statusLog,($recorded|ConvertTo-Json -Compress),$utf8)
  Reject {Assert-LocalPreparationHistory} '*workspaceGitlink*'
  [IO.File]::WriteAllBytes($statusLog,$firstJournal)
  Require (!(Test-Path $VersionState) -and !(Test-Path $request)) 'History checks allocated a release'
  'LOCAL_EARLY_SOURCE_BINDING_AND_RECEIPT_HISTORY_PASS'
  $requestData=[ordered]@{commit=$Commit;controllerCommit=$Commit;version='0.0.219';windowsVersion=$Version;
    buildId=$Version;sequence=219;publicBase=$PublicBase;channel='semantier-acceptance';repository='chris-han/hermes-agent';
    semantierScope='semantier-windows-x64/v1';schema=1}
  $ledger=[ordered]@{kind='semantier-windows-build-version-v1';version='0.0.219';sourceCommit=$Commit;reservedAt='2026-12-28T09:11:32Z'}
  [IO.File]::WriteAllText($request,($requestData|ConvertTo-Json),$utf8)
  [IO.File]::WriteAllText($VersionState,($ledger|ConvertTo-Json),$utf8)
  $built=[pscustomobject]@{stage='built';commit=$Commit;version='0.0.219';source=$BuildSource;publicBase=$PublicBase;cache=$BuildCache;
    msix=$Msix;sha256=$ExpectedInputSha256;request=$request;prepared=$prepared;inputs='fixture-original-toolchain'}
  $reserved=$built.PSObject.Copy();$reserved.stage='reserved';$reserved.sha256=''
  Write-RunEvent @{type='build';build=$reserved}
  Write-RunEvent @{type='output';message='fixture ENOSPC before signing'}
  $prior=[ordered]@{result='FAIL';commit=$Commit;binding=$script:SourceBinding;signing='NOT_RUN';installation='NOT_RUN';
    publication='NOT_RUN';error='fixture ENOSPC';sourceCleanup=@{status='PRESERVED'}}
  $failurePath=Join-Path $Output 'result.json';$priorJson=$prior|ConvertTo-Json -Depth 8
  [IO.File]::WriteAllText($failurePath,$priorJson,$utf8)
  Assert-LocalPreparationHistory
  $failureHash=Hash $failurePath
  Write-RunEvent @{type='build';build=$built}
  $prefix=[IO.File]::ReadAllBytes($statusLog);$prefixHash=Hash $statusLog
  $saved=$null;$rebound=$false;$receipt=[ordered]@{result='IN_PROGRESS';unsignedSha256=$ExpectedInputSha256}
  $script:runBinding='fixture-run';$script:checkpoints=@{}
  . $recover
  Require (!$script:checkpoints.ContainsKey('signed')) 'Preparation failure falsely imported a signed checkpoint'
  Require ((Hash $failurePath) -ceq $failureHash) 'Original failure receipt changed before normal signing'
  $events=@(Get-Content $statusLog|Where-Object {$_.Trim()}|ForEach-Object {$_|ConvertFrom-Json})
  $history=@($events|Where-Object {$_.type -ceq 'local-build-preparation-failure'})
  Require ($history.Count -eq 1) 'Original failure was not preserved exactly once'
  Require ($history[0].receiptSha256 -ceq $failureHash -and $history[0].checkpointPrefixSha256 -ceq $prefixHash) 'Failure or checkpoint evidence hash changed'
  Require (([Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($history[0].receiptBase64))) -ceq $priorJson) 'Raw failure bytes were not preserved'
  . $recover
  Require (@(Get-Content $statusLog|Where-Object {$_ -match '"type":"local-build-preparation-failure"'}).Count -eq 1) 'Identical replay duplicated history'

  $previous=$priorJson|ConvertFrom-Json
  $defaultId='7a76c0b5c57d4845a29ca56e429ed2c1'
  Require ((Resolve-LocalReservedBuildId $built $defaultId $false) -ceq $Version) 'Omitted historical default BuildId was not replaced by exact retained identity'
  $adopt=$ast.Find({param($n)$n -is [Management.Automation.Language.IfStatementAst] -and
    $n.Extent.Text.StartsWith('if($record -and !$ToolingQualification -and (Test-LocalCommitRecoveryMode)') -and
    $n.Extent.Text.Contains('$script:BuildId=Resolve-LocalReservedBuildId')},$true)
  Require ([bool]$adopt) 'Early BuildId adoption is not wired before source residue recovery'
  $record=$built;$script:ExplicitBuildId=$false;$BuildId=$defaultId
  . ([scriptblock]::Create($adopt.Extent.Text))
  Require ($BuildId -ceq $Version) 'Real early recovery branch retained the historical default'
  # Before the request is generated, an ordinary reserved run must still proceed.
  [IO.File]::Delete($request)
  $record=$reserved;$BuildId=$defaultId
  . ([scriptblock]::Create($adopt.Extent.Text))
  Require ($BuildId -ceq $defaultId) 'Pre-request reservation unexpectedly adopted a nonexistent request'
  $record=$built
  Reject {. ([scriptblock]::Create($adopt.Extent.Text))} '*request missing*'
  [IO.File]::WriteAllText($request,($requestData|ConvertTo-Json),$utf8)
  $BuildId=$Version
  $script:ExplicitBuildId=$true
  Require ((Resolve-LocalReservedBuildId $built $Version $true) -ceq $Version) 'Explicit exact BuildId refused'
  Reject {Resolve-LocalReservedBuildId $built $defaultId $true} '*BuildId*'
  $requestData.commit='d'*40;[IO.File]::WriteAllText($request,($requestData|ConvertTo-Json),$utf8)
  Reject {Resolve-LocalReservedBuildId $built $defaultId $false} '*request*'
  $requestData.commit=$Commit;[IO.File]::WriteAllText($request,($requestData|ConvertTo-Json),$utf8)
  $requestData.sequence='219';[IO.File]::WriteAllText($request,($requestData|ConvertTo-Json),$utf8)
  Reject {Resolve-LocalReservedBuildId $built $defaultId $false} '*sequence*'
  $requestData.sequence=219;[IO.File]::WriteAllText($request,($requestData|ConvertTo-Json),$utf8)
  $ledger.version='0.0.220';[IO.File]::WriteAllText($VersionState,($ledger|ConvertTo-Json),$utf8)
  Reject {Resolve-LocalReservedBuildId $built $defaultId $false} '*reservation*'
  $ledger.version='0.0.219';[IO.File]::WriteAllText($VersionState,($ledger|ConvertTo-Json),$utf8)
  $savedHash=$ExpectedInputSha256;$ExpectedInputSha256='0'*64
  Reject {. $recover} '*unsigned*';$ExpectedInputSha256=$savedHash
  [IO.File]::WriteAllText($Msix,'tampered bytes');Reject {. $recover} '*unsigned*'
  [IO.File]::WriteAllText($Msix,'fixture rebuilt unsigned bytes')
  $prior.commit='d'*40;[IO.File]::WriteAllText($failurePath,($prior|ConvertTo-Json -Depth 8),$utf8)
  Reject {. $recover} '*preparation*';$prior.commit=$Commit
  $prior.signing='PASS';[IO.File]::WriteAllText($failurePath,($prior|ConvertTo-Json -Depth 8),$utf8)
  Reject {. $recover} '*preparation*';$prior.signing='NOT_RUN'
  $prior.error='changed historical failure';[IO.File]::WriteAllText($failurePath,($prior|ConvertTo-Json -Depth 8),$utf8)
  Reject {. $recover} '*history*';$prior.error='fixture ENOSPC'
  [IO.File]::WriteAllText($failurePath,$priorJson,$utf8)
  $foreignBinding=($priorJson|ConvertFrom-Json);$foreignBinding.binding.runtimeHead='d'*40
  [IO.File]::WriteAllText($failurePath,($foreignBinding|ConvertTo-Json -Depth 8),$utf8)
  Reject {. $recover} '*source binding*'
  $ambiguous=($priorJson|ConvertFrom-Json);$ambiguous|Add-Member unsignedSha256 $null
  [IO.File]::WriteAllText($failurePath,($ambiguous|ConvertTo-Json -Depth 8),$utf8)
  Reject {. $recover} '*ambiguous*'
  [IO.File]::WriteAllText($failurePath,$priorJson,$utf8)
  $logSnapshot=[IO.File]::ReadAllBytes($statusLog)
  [IO.File]::AppendAllText($statusLog,"`n"+'{"type":"checkpoint","stage":"signed"}'+"`n",$utf8)
  Reject {. $recover} '*checkpoint*';[IO.File]::WriteAllBytes($statusLog,$logSnapshot)
  [IO.File]::AppendAllText($statusLog,"`n"+'{"type":"checkpoint",'+"`n",$utf8)
  Reject {. $recover} '*incomplete*';[IO.File]::WriteAllBytes($statusLog,$logSnapshot)
  $changedLog=[Text.Encoding]::UTF8.GetString($logSnapshot).Replace('fixture ENOSPC before signing','fixture ENOSPC before signing!')
  [IO.File]::WriteAllText($statusLog,$changedLog,$utf8)
  Reject {. $recover} '*history*';[IO.File]::WriteAllBytes($statusLog,$logSnapshot)
  $signed=Join-Path $Output 'SemantierAgent.msix';[IO.File]::WriteAllText($signed,'unowned signed artifact')
  Reject {. $recover} '*signed*';[IO.File]::Delete($signed)
  [IO.File]::WriteAllText(($signed+'.sha256'),'unowned signed sidecar')
  Reject {. $recover} '*signed*';[IO.File]::Delete(($signed+'.sha256'))
  $script:fakeSigns=0;$script:fakeSignatureChecks=0
  function Sign-Copy($Source,$Destination) {
    Require ((Hash $Source) -ceq $ExpectedInputSha256) 'Fixture signing reached mismatched bytes'
    $script:fakeSigns++;[IO.File]::Copy($Source,$Destination)
  }
  function Require-Signature($Path){$script:fakeSignatureChecks++}
  . $signingPath
  Require ($script:fakeSigns -eq 1 -and $script:fakeSignatureChecks -eq 0) 'Recovered run did not reach normal signing exactly once'
  Require ((Hash $failurePath) -ceq $failureHash) 'Original failure receipt was modified by recovery'
  # Independently exercise legitimate older signed import; its exact signature check must still run.
  $Output=Join-Path $root 'legacy';$null=[IO.Directory]::CreateDirectory($Output)
  $Commit='';$saved=$null;$rebound=$false;$script:checkpoints=@{};$receipt=[ordered]@{}
  $legacySigned=Join-Path $Output 'SemantierAgent.msix';[IO.File]::WriteAllText($legacySigned,'fixture legacy signed')
  $legacyReceipt=[ordered]@{result='FAIL';unsignedSha256=$ExpectedInputSha256;plan=@{sourceCommit=$SourceCommit};
    sha256=(Hash $legacySigned);signedMsix=$legacySigned}
  $legacyPath=Join-Path $Output 'result.json'
  [IO.File]::WriteAllText($legacyPath,($legacyReceipt|ConvertTo-Json -Depth 8),$utf8)
  . $recover
  Require ($script:checkpoints.ContainsKey('signed')) 'Verified legacy signed artifact not imported'
  $signed=$legacySigned;. $signingPath
  Require ($script:fakeSigns -eq 1 -and $script:fakeSignatureChecks -eq 1) 'Verified legacy signed resume did not validate the signature without re-signing'
  [IO.File]::WriteAllText($legacySigned,'tampered legacy signed')
  $script:checkpoints=@{};Reject {. $recover} '*signed artifact differs*'
  Require (!$script:checkpoints.ContainsKey('signed')) 'Tampered legacy artifact imported'
  [IO.File]::Delete($legacySigned)
  $legacyReceipt.sha256=$null;$legacyReceipt.signedMsix=$null
  [IO.File]::WriteAllText($legacyPath,($legacyReceipt|ConvertTo-Json -Depth 8),$utf8)
  [IO.File]::WriteAllText(($legacySigned+'.sha256'),'unowned signed sidecar')
  Reject {. $recover} '*ambiguous signed*'
  Write-Output 'PASS: actual local recovery branch, preserved raw failure and checkpoint prefix, exact BuildId/ledger/request, tampering/ambiguous signed guards, normal mocked signing and verified legacy signed resume'
} finally {
  if($lease){$lease.Dispose()}
  if(Test-Path -LiteralPath $root){
    $target=[IO.Path]::GetFullPath($root);$temp=[IO.Path]::GetFullPath([IO.Path]::GetTempPath()).TrimEnd([IO.Path]::DirectorySeparatorChar)+[IO.Path]::DirectorySeparatorChar
    if(!$target.StartsWith($temp,[StringComparison]::OrdinalIgnoreCase) -or !(Split-Path -Leaf $target).StartsWith('local-build-recovery-')){throw 'Unsafe fixture cleanup target'}
    [IO.Directory]::Delete($target,$true)
  }
}
