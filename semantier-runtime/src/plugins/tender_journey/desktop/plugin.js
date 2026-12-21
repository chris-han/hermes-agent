import { createElement as h, useCallback, useEffect, useId, useMemo, useRef, useState } from 'react'
import * as pluginSdk from '@hermes/plugin-sdk'
import {
  Button, Input, Textarea, Select, SelectContent, SelectItem, SelectTrigger, SelectValue,
  useTheme,
  host, useValue, usePluginI18n, ROUTES_AREA, SIDEBAR_NAV_AREA, PALETTE_AREA
} from '@hermes/plugin-sdk'
export function useTenderApi(cloudOrigin, managed, session, rest) {
  return useCallback((path, options = {}) => {
    if (!cloudOrigin) return Promise.reject(new Error('Select Semantier Cloud in Core Chat to open Tender Workbench.'))
    const operation = new URL('/api/plugins/tender_journey' + path, cloudOrigin)
    if (managed && session) operation.searchParams.set('session_ref', session)
    if (!window.hermesDesktop) {
      return rest(operation.pathname.slice('/api/plugins/tender_journey'.length) + operation.search, options)
    }
    return window.hermesDesktop.workspace.tenderReview(cloudOrigin,
      operation.pathname + operation.search, options.method || 'GET', options.body)
  }, [cloudOrigin, managed, session, rest])
}


// The shared document canvas is supplied by Workbench hosts that wire in the
// Unified Renderer. Native Hermes Desktop hosts may not expose it yet, so keep
// the plugin SDK capability optional and let the existing unavailable state
// handle that host.
const OfficeDocumentRendererSlot = pluginSdk.OfficeDocumentRendererSlot

const LOCALES = {
  "en": {
    documentCanvasUnavailable: "The shared document viewer is unavailable in this host.",
    documentCanvasLanguage: "en",
    compareRevision: "Compare with the original clause",
    originalWording: "Original wording",
    revisedWording: "Selected revised wording",
    importSuccessor: "Edit a copy externally, then import the revised DOCX and select the revised clause.",
    recheckRevision: "Recheck selected revision and save report",
    loadPriorProposals: "Find prior document proposals",
    noPriorProposals: "No prior proposal is available for this review.",
    resumePriorProposal: "Continue from this proposal",
    priorProposalChanged: "The selected proposal no longer matches this review.",
    saveManualRevisionReport: "Save manual revision report",
    noEligibleLawPack: "No eligible Law Pack is available. This report records the selected review and states that legal automation was unavailable.",
    askAboutClause: "Ask Semantier about this clause",
    questionForChat: "Question about the selected clause",
    openQuestionInChat: "Continue in Chat",
    sendFocusedQuestion: "Send with this clause",
    focusedQuestionHandedOff: "The question was handed to Chat.",
    focusedQuestionUnavailable: "The question could not be sent with its selected clause.",
    sendReviewFollowup: "Send review-wide follow-up",
    reviewFollowupUnavailable: "This continuation has changed. Reopen the review before sending.",
    deferQuestion: "Defer",
    resumeQuestion: "Resume question",
    reviewRole: "Review role",
    selfReview: "Author self-review",
    professionalReview: "Professional review",
    authorReplacement: "Proposed wording for your clause",
    reviewerReplacement: "Recommended wording for the author",
    retainOriginal: "Keep original wording",
    saveAssessment: "Save reviewer assessment",
    recordConcern: "Record concern",

    linkedConditions: n => `${n} linked necessary conditions remain unresolved. An unknown result does not establish a violation or legal finding. Policy adoption is unverified.`,
    ruleOutcome: outcome => `Recorded rule outcome: ${outcome}`,
    packIdentity: (pack, release) => `Package ${pack} · release ${release}`,
    executionParity: (parity, count) => `Native execution and saved report agree (${parity}). Unknown rules: ${count}.`,
    hostedExecution: count => `Hosted execution saved the advisory report. Unknown rules: ${count}.`,
    "conditionsSatisfied": "Recorded rule conditions are satisfied",
    "qualificationMissing": "Mandatory qualification evidence is not established",
    "inputMissing": "A material input remains unresolved",
    "unsupportedSemantics": "Rule semantics are unsupported",
    "conditionUnsatisfied": "A necessary condition is not satisfied",
    "exceptionSatisfied": "A recorded exception is satisfied",
    "frozenSource": "Frozen source edition",
    "localExecution": "Local native execution: ",
    "counterfactualNotice": "COUNTERFACTUAL — these are not observed document facts.",
    "observedNotice": "Observed facts only; missing inputs remain UNKNOWN.",
    "docxTooLarge": "DOCX size exceeds 20 MiB",
    "selectAdmittedPack": "Select an admitted Tender Law Knowledge Pack first",
    "selectSourceAndPack": "Select a source occurrence and download a published Knowledge Pack first",
    "releaseMismatch": "Selected release does not match the downloaded package",
    "evaluationVerified": "Evaluated and verified by the local native deterministic runtime.",
    "reopenedReviewPins": "Reopened immutable review. The stored evaluation is shown with its original pins.",
    "reviewSaved": "Review saved with the exact model, evidence and native-replayed preview.",
    "author": "Author: ",
    "savedReviewReopened": "Exact saved review reopened.",
    "reportSaved": "Immutable documentary report saved.",
    "proposedDocumentDecision": "Proposed document review",
    "documentDecisionUnknowns": "Unresolved questions",
    "documentDecisionEvidence": "Source evidence",
    "documentDecisionContributions": "Clause conversations",
    "scopedClauseSources": "Source clauses for this conversation",
    "startClauseConversation": "Start clause conversation",
    "combineClauseConversations": "Combine selected clause conversations",
    "combinedReviewQuestion": "Question for both clauses",
    "clauseConversation": "Clause conversation",
    "clauseResult": "Committed clause result",
    "reviewDocumentStart": "Shared document range start",
    "reviewDocumentEnd": "Shared document range end",
    "reviewClauseStart": "Clause range start",
    "reviewClauseEnd": "Clause range end",
    "clauseQuestion": "Question for this clause",
    "reviewClause": "Review clause",
    "noClauseResult": "No committed result for this document revision.",
    "saveCombinedClauseReview": "Save proposed combined review",
    sourceParagraph: position => `Paragraph ${position}`,
    "reportLawPackVersion": "Law Pack version used by this report",
    "openCitedTenderOriginal": "Open cited Tender original",
    "returnToCitingReport": "Return to citing report",
    "reportSourceUnavailable": "The prepared document does not match the source pinned by this report.",
    "registeredLaw": "Registered law",
    currentIncludedPackVersion: version => `Law Pack currently included in this workspace · v${version}`,
    "packVersionImpactUnknown": "This report remains pinned to its original version. The effect of using the included pack for this case has not been assessed.",
    "frozenReport": "Frozen report: current selections do not rebind its source or review snapshot.",
    "savedReportReopened": "Exact saved report reopened.",
    docxDownload: hash => `DOCX download requested. Verified content: ${hash}`,
    "reportHistory": "Saved report history",
    "loadPriorReports": "Show reports for earlier document versions",
    "noPriorReports": "No saved reports for earlier document versions in this session.",
    "openPriorReport": "Open earlier report ",
    "proposedCorrection": "Proposed change",
    "documentaryChangeText": "Proposed text for the selected occurrence",
    "submitDocumentaryChange": "Save proposed change",
    "correctionImpactUnknown": "Change proposed. Impact on related work has not been assessed.",
    "historicalReport": "Historical immutable report reopened.",
    "reviewHistory": "Saved review history",
    "resetScenario": "Reset to saved scenario",
    "addScenarioToChat": "Add scenario reference to Chat",
    "addSavedChoiceToChat": "Add saved choice to Chat draft",
    "scenarioInChat": "Scenario reference added to the Chat draft.",
    "scenarioChatUnavailable": "Open Chat for this review session to add its scenario reference.",
    "scenarioReopened": "Exact what-if scenario reopened.",
    "savedScenarios": "Saved what-if scenarios",
    "scenarioHistoryUnavailable": "Saved scenarios are temporarily unavailable.",
    "ruleProof": "Rule, version and full proof",
    "jointRequirements": "All mandatory qualifications must be established jointly; one alone cannot qualify the conclusion.",
    "knowledge": "Knowledge",
    "assets": "My Assets",
    "documents": "Documents",
    "packs": "Law Packs",
    "noPack": "No admitted pack is available in this workspace context",
    "coverage": "Catalog coverage",
    "catalogComplete": "Collection complete for this scope",
    "catalogIncomplete": "Latest collection incomplete",
    "catalogAttempt": "Last attempt (UTC)",
    "catalogLastComplete": "Last completed collection (UTC)",
    "catalogOriginal": "Last collected original",
    "catalogRevisions": "Revision review work",
    "catalogReplay": "Historical replay",
    "catalogLastReplay": "Last completed replay (UTC)",
    "unknownCoverage": "Unknown. A complete current discovery scan is unverified.",
    "reports": "Saved review reports",
    "review": "Review a Tender",
    "downloadPack": "Download selected published pack",
    "findTenderClause": "Find tender clause",
    "organization": "Organization: ",
    "workspace": "Workspace: ",
    "nativeProfile": "Native profile: ",
    "document": "Document: ",
    "openSavedReport": "Open saved report ",
    "binding": "Binding: ",
    "semantics": "Semantics: ",
    "sourceVersion": "Source version: ",
    "docxImported": "Original DOCX imported through governed upload and preparation.",
    "packDownloaded": "Exact published Knowledge Pack downloaded and its immutable package hash verified.",
    "hostedPackDownloaded": "The selected Knowledge Pack was retrieved from Workspace publication.",
    "reportReopened": "Exact immutable saved report reopened; its original pins and derivative remain unchanged.",
    "passageCount": n => `${n} retained source passages`,
    "tenderLawReview": "Tender Law Review",
    "openTenderLawReview": "Open Tender Law Review",
    "advisoryNotALegalFinding": "ADVISORY / NOT A LEGAL FINDING",
    "runTheExactPublishedAdmittedKnowledge": "Run the exact published, admitted Knowledge Pack in the embedded Semantier Runtime. Missing facts remain UNKNOWN; this is not a legal finding.",
    "working": "Working…",
    "workspaceReviewSessions": "Workspace review sessions",
    "managedSignIn": "Semantier Cloud account",
    "account": "Account",
    "tenderReviewSession": "Tender review session",
    "openReviewSession": "Open review session",
    "reloadSavedReview": "Reload saved review",
    "changeReviewSession": "Change review session",
    "disconnectReview": "Disconnect review",
    "openOriginalDocxWithNativeFile": "Open original DOCX with native file picker",
    "openOriginalDocx": "Open original DOCX",
    "publishedTenderLawKnowledgePack": "Published Tender Law Knowledge Pack",
    includedLawPack: version => `Included · Article 33 · v${version}`,
    "includedLawPackUnavailable": "The signed workspace could not resolve the included release.",
    "admittedPacks": "Additional packs admitted to this workspace",
    "noAdmittedPacks": "No additional admitted Law Packs in this workspace.",
    "admittedPacksUnavailable": "Admitted Law Packs could not be read for this workspace.",
    "loadingAdmittedPacks": "Reading admitted Law Packs.",
    "suggestedIntentRole": "Suggested",
    "decisionDesign": "Decision Design",
    "developmentScenariosOnly": "To compare saved scenarios, open this review in a DEVELOPMENT workspace.",
    "weightedResult": "Governed what-if result",
    "weightedUnavailable": "Numeric feasible region unavailable",
    "weightedInside": "Inside the numeric feasible region",
    "weightedOutside": "Outside the numeric feasible region",
    "weightedPrice": "Price",
    "weightedEdit": "Explore weighted allocation",
    "weightedFloorSelector": "Price-floor obligation",
    "weightedSecondSelector": "Second weight",
    "weightedUnit": "Basis points",
    "weightedInvalidFacts": "Correct the facts JSON before editing the weights.",
    "weightedSecond": "Second weight",
    "weightedResidual": "Residual",
    "weightedUnknown": "Unknown",
    "weightedChart": "Feasible region: horizontal price weight, vertical second weight",
    "weightedApplicability": "Rule applicability",
    "weightedApplies": "Applies",
    "weightedDoesNotApply": "Does not apply",
    "weightedNA": "Not applicable",
    "weightedEvidenceUnknown": "Unresolved facts or evidence",
    "weightedModelUnknown": "Undetermined by the current rule model",
    "weightedConflict": "Conflicting applicability evidence",
    "weightedAssurance": "Formal assurance scope",
    "weightedTheorem": "Lean 4.20 kernel-checked the three-weight model for an applicable supplied floor. The theorem covers nonnegative integer basis-point weights summing to 100% and meeting that floor.",
    "weightedConformance": "Nine boundary cases provide implementation conformance evidence. Assess applicability, evidentiary sufficiency, procedural validity, legal interpretation and authority to act separately.",
    "decisionIntentEvidence": "Decision intent evidence",
    "findIntentEvidence": "Find intent evidence",
    "selectIntentPassage": "Select intent passage",
    "noDesignReference": "Add and prepare a design reference in Workspace Materials.",
    "noIntentPassages": "No matching passages.",
    "intentAwaitingConfirmation": "Objectives and preferences await confirmation.",
    "intentObjective": "Objective",
    "intentPreference": "Preference",
    "intentAssumption": "Assumption",
    "intentPotentialConstraint": "Potential constraint",
    "intentRole": "Intent role",
    "intentInterpretation": "Reviewer interpretation",
    "queueIntent": "Queue for confirmation",
    "removeQueuedIntent": "Remove from queue",
    "queuedIntent": "Intent awaiting confirmation",
    "confirmIntent": "Confirm queued intent",
    "removeIntent": "Remove",
    "compareSavedAlternatives": "Compare saved alternatives",
    "compareAlternatives": "Compare alternatives",
    "comparisonEvidence": "Objective evidence and assessments",
    "loadComparisons": "Load saved comparisons",
    "noSavedComparisons": "No saved comparisons.",
    "reopenComparison": "Reopen comparison",
    "saveComparison": "Save comparison and choice",
    "chooseScenario": "Choose a scenario",
    "choiceReason": "Reason for the choice",
    "savedChoice": "Saved choice",
    "compareSaveFailed": "Unable to save or reopen this comparison.",
    "compareScope": "Enter hypothetical assessments on a common scale. Comparison covers the selected scenarios and tested weight constraint.",
    "compareNeedScenarios": "Save at least two weighted scenarios with the same confirmed objectives.",
    "compareSelectTwo": "Select at least two saved alternatives.",
    "compareSelectPriority": "Choose both a confirmed preference and its priority objective, or leave both unset.",
    "compareUnit": "Unit",
    "compareDirection": "Direction",
    "compareBasis": "Assessment basis",
    "compareMax": "Maximize",
    "compareMin": "Minimize",
    "comparePreference": "Confirmed preference",
    "comparePriority": "Priority objective",
    "compareNone": "None selected",
    "applyComparisonPriority": "Use this priority",
    "comparePriorityQuestion": "Which objective should take priority for this comparison?",
    "compareConditionalPriority": "The preferred alternative depends on the objective that takes priority.",
    "objectiveTradeoffs": "Objective tradeoffs",
    "comparisonDecisionValues": "Decision values",
    "comparisonBasisPoints": "bp",
    "comparisonStatus": "Comparison status",
    "comparisonBasisGroup": "Comparison basis",
    "comparisonNoFeasible": "None of the compared alternatives meets this tested constraint. Change the allocation before comparing again.",
    "comparisonInspectApplicability": "Inspect this scenario’s rule applicability and missing evidence.",
    "comparisonAssessObjective": "Assess before comparing again",
    "comparisonStale": "The comparison inputs changed. Compare again to update the result.",
    "scenarioNeedsEvaluation": "The current inputs have no evaluation. Run an evaluation or reset to the saved scenario.",
    "comparisonEmptyFrontier": "No nondominated alternative is established in this comparison.",
    "compareIncomplete": "Incomplete comparison. Recommendation withheld.",
    "compareNondominated": "Nondominated",
    "compareDominated": "Dominated",
    "compareInfeasible": "Outside the feasible slice",
    "compareUnresolved": "Feasibility unresolved",
    "compareMissing": "Missing objective values",
    "compareRecommended": "Recommended for this priority",
    "compareFailed": "Comparison failed. Check the shared evidence and rule basis.",
    "downloadOneExactAdmittedReleaseFrom": "Download one exact admitted release from the authenticated Runtime. Its package and release pins are verified before native execution.",
    "admittedLawRelease": "Admitted law release",
    "downloadPublishedPack": "Download published pack",
    "runPublishedPackAndSaveAdvisory": "Run published pack and save advisory",
    "nativeExecutionReceipt": "Native execution receipt",
    "savedDevelopmentReviewReports": "Saved DEVELOPMENT review reports",
    "documentSource": "Document source",
    "findAClause": "Find a clause",
    "showingUpToMatchingSourceOccurrences": "Showing up to 60 matching source occurrences; search covers the retained document.",
    "selectedOriginalClause": "Selected original clause",
    "documentOccurrenceAndExactAnchor": "Document occurrence and exact anchor",
    "noDocumentSelected": "No document selected",
    "developmentModel": "Development model",
    "observationMode": "Observation mode",
    "observedDocumentFacts": "Observed document facts",
    "counterfactualNotDocumentFacts": "Counterfactual — not document facts",
    "developmentFacts": "Development facts",
    "nativeDevelopmentFacts": "Native development facts",
    "observationBasis": "Observation basis",
    "nativeObservationBasis": "Native observation basis",
    "evaluateSelectedDevModel": "Evaluate selected DEV model",
    "ruleOutcomesAndEvidence": "Rule outcomes and evidence",
    "executionReceipt": "Execution receipt",
    "sourceLawAndRuleLineage": "Source law and rule lineage",
    "reviewerDisposition": "Reviewer disposition",
    "leaveUnresolved": "Leave unresolved",
    "requestMaterial": "Request material",
    "requestedMaterial": "Requested material",
    "advisoryNote": "Advisory note",
    "nativeAdvisoryNote": "Native advisory note",
    "saveDevelopmentReview": "Save development review",
    "savedReview": "Saved review",
    "reopenSavedReview": "Reopen saved review",
    "generateDevelopmentReport": "Generate development report",
    "annotatedDocx": "Annotated DOCX",
    "reopenSavedReport": "Reopen saved report",
    "exportAnnotatedDocx": "Export annotated DOCX",
    "sourceGroundedReport": "Source-grounded advisory report",
    "sourceGroundedReportLimit": "Model-assisted opinion recorded. Independent legal validation and native determination remain unestablished.",
    "downloadReportJson": "Download JSON report",
    "reportJsonDownloaded": "JSON report downloaded",
    "signedInSelectTheRetainedTender": "Signed in. Select the retained Tender review session.",
    "retainedDocumentAndExactModelCatalog": "Retained document and exact model catalog loaded.",
    "exactRuleProofUnavailableMissingConditions": "Exact rule proof unavailable. Missing conditions are not inferred.",
    "applicabilityNotYetEstablished": "Applicability not yet established"
  },
  "zh": {
    documentCanvasUnavailable: "当前应用无法使用共享文档查看器。",
    documentCanvasLanguage: "zh",
    compareRevision: "与原条款对比",
    originalWording: "原始文本",
    revisedWording: "所选修订文本",
    importSuccessor: "请在外部编辑副本，导入修订后的 DOCX，然后选择修订条款。",
    recheckRevision: "复核所选修订并保存报告",
    loadPriorProposals: "查找原文修改建议",
    noPriorProposals: "此审阅没有可用的原文修改建议。",
    resumePriorProposal: "从此建议继续",
    priorProposalChanged: "所选修改建议与当前审阅不再匹配。",
    saveManualRevisionReport: "保存人工修订复核报告",
    noEligibleLawPack: "当前没有符合条件的法律知识包。此报告记录本次审阅，并注明法律自动化暂不可用。",
    askAboutClause: "向 Semantier 询问此条款",
    questionForChat: "关于所选条款的问题",
    openQuestionInChat: "在聊天中继续",
    sendFocusedQuestion: "发送并引用此条款",
    focusedQuestionHandedOff: "问题已交给聊天。",
    focusedQuestionUnavailable: "无法将问题与所选条款一起发送。",
    sendReviewFollowup: "发送全篇审查的后续问题",
    reviewFollowupUnavailable: "延续的上下文已变更。请重新打开审查后再发送。",
    deferQuestion: "稍后处理",
    resumeQuestion: "继续提问",
    reviewRole: "审阅角色",
    selfReview: "作者自审",
    professionalReview: "专业审阅",
    authorReplacement: "为此条款拟定替换文本",
    reviewerReplacement: "向作者建议替换文本",
    retainOriginal: "保留原文",
    saveAssessment: "保存审阅意见",
    recordConcern: "记录疑虑",

    linkedConditions: n => `仍有 ${n} 项已关联的必要条件未确定。未知结果不代表违规或法律认定。政策采纳状态未经验证。`,
    ruleOutcome: outcome => `记录的规则结果：${outcome}`,
    packIdentity: (pack, release) => `知识包 ${pack} · 发布版本 ${release}`,
    executionParity: (parity, count) => `本机执行与已保存报告一致（${parity}）。结果未知的规则：${count} 项。`,
    hostedExecution: count => `已通过托管执行保存审阅报告。结果未知的规则：${count} 项。`,
    "conditionsSatisfied": "记录中的规则条件已满足",
    "qualificationMissing": "尚未确立必备资格的证据",
    "inputMissing": "一项关键输入仍未确定",
    "unsupportedSemantics": "暂不支持该规则语义",
    "conditionUnsatisfied": "一项必要条件未满足",
    "exceptionSatisfied": "符合记录中的例外条件",
    "frozenSource": "已冻结的来源版本",
    "localExecution": "本机原生执行：",
    "counterfactualNotice": "反事实假设：这些内容并非文档中观察到的事实。",
    "observedNotice": "仅包含已观察事实，缺失输入仍为未知。",
    "docxTooLarge": "DOCX 文件超过 20 MiB",
    "selectAdmittedPack": "请先选择已准入的招标法律知识包",
    "selectSourceAndPack": "请先选择原文位置并下载已发布的知识包",
    "releaseMismatch": "所选发布版本与下载的知识包不一致",
    "evaluationVerified": "已由本机确定性运行时评估并验证。",
    "reopenedReviewPins": "已重新打开不可变审阅。评估结果使用原有版本引用。",
    "reviewSaved": "审阅及其对应的模型、证据和本机重放预览已保存。",
    "author": "作者：",
    "savedReviewReopened": "已重新打开指定的审阅。",
    "reportSaved": "已保存不可变文档报告。",
    "proposedDocumentDecision": "文档审阅建议",
    "documentDecisionUnknowns": "尚未解决的问题",
    "documentDecisionEvidence": "来源证据",
    "documentDecisionContributions": "条款对话",
    "scopedClauseSources": "此对话的来源条款",
    "startClauseConversation": "开始条款对话",
    "combineClauseConversations": "合并所选条款对话",
    "combinedReviewQuestion": "关于两个条款的问题",
    "clauseConversation": "条款对话",
    "clauseResult": "已提交的条款结果",
    "reviewDocumentStart": "共享文档范围起始段",
    "reviewDocumentEnd": "共享文档范围结束段",
    "reviewClauseStart": "条款范围起始段",
    "reviewClauseEnd": "条款范围结束段",
    "clauseQuestion": "关于此条款的问题",
    "reviewClause": "审阅条款",
    "noClauseResult": "此文档版本尚无已提交的结果。",
    "saveCombinedClauseReview": "保存合并审阅建议",
    sourceParagraph: position => `第 ${position} 段`,
    "reportLawPackVersion": "此报告所用的法律知识包版本",
    "openCitedTenderOriginal": "查看报告引用的招标原文",
    "returnToCitingReport": "返回引用报告",
    "reportSourceUnavailable": "已准备的文件与此报告固定的原文不匹配。",
    "registeredLaw": "已登记法规",
    currentIncludedPackVersion: version => `当前工作区随附的法律知识包 · v${version}`,
    "packVersionImpactUnknown": "此报告仍使用原版本。使用当前随附知识包对本案的影响尚未评估。",
    "frozenReport": "报告已冻结。当前选择不会改变其来源或审阅快照。",
    "savedReportReopened": "已重新打开指定的报告。",
    docxDownload: hash => `已请求下载 DOCX。已验证内容：${hash}`,
    "reportHistory": "已保存的报告历史",
    "loadPriorReports": "查看早期文档版本的报告",
    "noPriorReports": "此会话没有早期文档版本的已保存报告。",
    "openPriorReport": "打开早期报告 ",
    "proposedCorrection": "建议修改",
    "documentaryChangeText": "所选原文位置的建议文本",
    "submitDocumentaryChange": "保存修改建议",
    "correctionImpactUnknown": "已记录修改建议。关联工作的影响尚未评估。",
    "historicalReport": "已重新打开历史不可变报告。",
    "reviewHistory": "已保存的审阅历史",
    "resetScenario": "重置到已保存情景",
    "addScenarioToChat": "将情景引用加入聊天",
    "addSavedChoiceToChat": "将已保存的选择加入聊天草稿",
    "scenarioInChat": "已将情景引用加入聊天草稿。",
    "scenarioChatUnavailable": "请打开此审阅会话的聊天，再添加情景引用。",
    "scenarioReopened": "已重新打开精确的权重情景。",
    "savedScenarios": "已保存的推演情景",
    "scenarioHistoryUnavailable": "暂时无法打开已保存的推演情景。",
    "ruleProof": "规则、版本及完整证明",
    "jointRequirements": "所有必备条件必须同时成立，单个条件不足以得出结论。",
    "knowledge": "知识",
    "assets": "我的资产",
    "documents": "文档",
    "packs": "法律知识包",
    "noPack": "当前工作区上下文中没有可用的已准入知识包",
    "coverage": "目录覆盖",
    "catalogComplete": "已完成本范围采集",
    "catalogIncomplete": "本次采集未完成",
    "catalogAttempt": "最近尝试（UTC）",
    "catalogLastComplete": "最近完成采集（UTC）",
    "catalogOriginal": "上次采集的原文",
    "catalogRevisions": "修订审阅工作",
    "catalogReplay": "历史回放",
    "catalogLastReplay": "最近完成回放（UTC）",
    "unknownCoverage": "未知。尚未验证完整的当前发现扫描。",
    "reports": "已保存的审阅报告",
    "review": "审阅招标文件",
    "downloadPack": "下载所选的已发布知识包",
    "findTenderClause": "查找招标条款",
    "organization": "组织：",
    "workspace": "工作区：",
    "nativeProfile": "本机配置：",
    "document": "文档：",
    "openSavedReport": "打开已保存的报告 ",
    "binding": "绑定：",
    "semantics": "语义：",
    "sourceVersion": "来源版本：",
    "docxImported": "原始 DOCX 已通过受治理的上传和准备流程导入。",
    "packDownloaded": "已下载指定的已发布知识包并验证其不可变哈希。",
    "hostedPackDownloaded": "已从工作空间发布版本获取所选知识包。",
    "reportReopened": "已重新打开指定的不可变报告。原有版本引用和衍生文档保持不变。",
    "passageCount": n => `${n} 处保留的来源段落`,
    "tenderLawReview": "招标法律审阅",
    "openTenderLawReview": "打开招标法律审阅",
    "advisoryNotALegalFinding": "仅供参考，不构成法律认定",
    "runTheExactPublishedAdmittedKnowledge": "在内置 Semantier Runtime 中运行已发布且获准使用的确切知识包。缺失事实仍为未知，此结果不构成法律认定。",
    "working": "处理中…",
    "workspaceReviewSessions": "工作区审阅会话",
    "managedSignIn": "Semantier Cloud 账号",
    "account": "账号",
    "tenderReviewSession": "招标审阅会话",
    "openReviewSession": "打开审阅会话",
    "reloadSavedReview": "重新加载已保存的审阅",
    "changeReviewSession": "切换审阅会话",
    "disconnectReview": "断开审阅连接",
    "openOriginalDocxWithNativeFile": "选择原始 DOCX 文件",
    "openOriginalDocx": "打开原始 DOCX",
    "publishedTenderLawKnowledgePack": "已发布的招标法律知识包",
    includedLawPack: version => `已包含 · 第三十三条 · v${version}`,
    "includedLawPackUnavailable": "当前登录工作区无法解析此随附版本。",
    "admittedPacks": "工作区已准入的其他知识包",
    "noAdmittedPacks": "此工作区暂无已准入的其他法律知识包。",
    "admittedPacksUnavailable": "暂时无法读取此工作区已准入的法律知识包。",
    "loadingAdmittedPacks": "正在读取已准入的法律知识包。",
    "suggestedIntentRole": "建议",
    "decisionDesign": "决策推演",
    "developmentScenariosOnly": "仅可在开发环境工作区比较已保存的情景。",
    "weightedResult": "权重情景结果",
    "weightedUnavailable": "未确定数值可行域",
    "weightedInside": "在数值可行域内",
    "weightedOutside": "超出数值可行域",
    "weightedPrice": "价格权重",
    "weightedEdit": "权重情景",
    "weightedFloorSelector": "价格权重下限",
    "weightedSecondSelector": "第二权重",
    "weightedUnit": "基点",
    "weightedInvalidFacts": "请先修正事实 JSON，再编辑权重。",
    "weightedSecond": "第二权重",
    "weightedResidual": "剩余权重",
    "weightedUnknown": "未知",
    "weightedChart": "横轴为价格权重，纵轴为第二权重",
    "weightedApplicability": "规则适用性",
    "weightedApplies": "适用",
    "weightedDoesNotApply": "不适用",
    "weightedNA": "不适用",
    "weightedEvidenceUnknown": "待事实或证据确认",
    "weightedModelUnknown": "现有规则模型无法确定",
    "weightedConflict": "适用依据冲突",
    "weightedAssurance": "形式化验证范围",
    "weightedTheorem": "Lean 4.20 内核已验证三项权重模型。给定适用的下限，权重为非负整数基点，总和为 100%，且价格权重满足下限。",
    "weightedConformance": "九个边界用例提供实现一致性证据。适用性、证据充分性、程序有效性、法律解释和实施权限分别判断。",
    "decisionIntentEvidence": "决策意图证据",
    "findIntentEvidence": "查找意图证据",
    "selectIntentPassage": "选择意图原文",
    "noDesignReference": "请在工作区的材料栏添加并准备设计参考文件。",
    "noIntentPassages": "没有匹配的原文。",
    "intentAwaitingConfirmation": "目标和偏好尚待确认。",
    "intentObjective": "目标",
    "intentPreference": "偏好",
    "intentAssumption": "假设",
    "intentPotentialConstraint": "潜在约束",
    "intentRole": "意图类型",
    "intentInterpretation": "审阅者解读",
    "queueIntent": "加入待确认列表",
    "removeQueuedIntent": "移出待确认列表",
    "queuedIntent": "待确认的意图",
    "confirmIntent": "确认所列意图",
    "removeIntent": "移除",
    "compareSavedAlternatives": "比较已保存方案",
    "compareAlternatives": "比较方案",
    "comparisonEvidence": "目标证据和评估值",
    "loadComparisons": "加载已保存的比较",
    "noSavedComparisons": "暂无已保存的比较。",
    "reopenComparison": "重新打开比较",
    "saveComparison": "保存比较和选择",
    "chooseScenario": "选择情景",
    "choiceReason": "选择理由",
    "savedChoice": "已保存的选择",
    "compareSaveFailed": "无法保存或重新打开此比较。",
    "compareScope": "请按同一尺度填写假设性评估。比较仅覆盖所选情景及已检验的权重约束。",
    "compareNeedScenarios": "请保存至少两个确认了相同目标的权重情景。",
    "compareSelectTwo": "请选择至少两个已保存的备选方案。",
    "compareSelectPriority": "请同时选择已确认的偏好及其优先目标，或将两项留空。",
    "compareUnit": "单位",
    "compareDirection": "方向",
    "compareBasis": "评估依据",
    "compareMax": "最大化",
    "compareMin": "最小化",
    "comparePreference": "已确认的偏好",
    "comparePriority": "优先目标",
    "compareNone": "未选择",
    "applyComparisonPriority": "采用此优先目标",
    "comparePriorityQuestion": "此次比较应优先考虑哪个目标？",
    "compareConditionalPriority": "优先目标不同，适合的方案也不同。",
    "objectiveTradeoffs": "目标权衡",
    "comparisonDecisionValues": "决策值",
    "comparisonBasisPoints": "基点",
    "comparisonStatus": "比较状态",
    "comparisonBasisGroup": "比较依据",
    "comparisonNoFeasible": "本次比较的方案均未满足所检验的约束。请调整权重后重新比较。",
    "comparisonInspectApplicability": "请核查此情景的规则适用性与缺失证据。",
    "comparisonAssessObjective": "重新比较前请评估",
    "comparisonStale": "比较输入已更改。请重新比较以更新结果。",
    "scenarioNeedsEvaluation": "当前输入尚未评估。可重新评估，或恢复已保存的情景。",
    "comparisonEmptyFrontier": "本次比较尚未确定非支配方案。",
    "compareIncomplete": "比较不完整，暂不提供推荐。",
    "compareNondominated": "非支配",
    "compareDominated": "被支配",
    "compareInfeasible": "超出可行范围",
    "compareUnresolved": "可行性待确认",
    "compareMissing": "缺少目标值",
    "compareRecommended": "按此优先目标推荐",
    "compareFailed": "比较失败。请检查证据和规则依据是否相同。",
    "downloadOneExactAdmittedReleaseFrom": "从已验证身份的 Runtime 下载指定的准入版本。原生执行前会验证知识包及其发布版本。",
    "admittedLawRelease": "已准入的法律版本",
    "downloadPublishedPack": "下载已发布的知识包",
    "runPublishedPackAndSaveAdvisory": "运行已发布的知识包并保存审阅意见",
    "nativeExecutionReceipt": "原生执行凭证",
    "savedDevelopmentReviewReports": "已保存的开发环境审阅报告",
    "documentSource": "文档来源",
    "findAClause": "查找条款",
    "showingUpToMatchingSourceOccurrences": "最多显示 60 处匹配内容，搜索范围为保留的原始文档。",
    "selectedOriginalClause": "所选原文条款",
    "documentOccurrenceAndExactAnchor": "原文位置与精确锚点",
    "noDocumentSelected": "未选择文档",
    "developmentModel": "开发模型",
    "observationMode": "观察模式",
    "observedDocumentFacts": "文档中观察到的事实",
    "counterfactualNotDocumentFacts": "反事实假设",
    "developmentFacts": "开发验证事实",
    "nativeDevelopmentFacts": "原生开发验证事实",
    "observationBasis": "观察依据",
    "nativeObservationBasis": "原生观察依据",
    "evaluateSelectedDevModel": "评估所选开发模型",
    "ruleOutcomesAndEvidence": "规则结果与证据",
    "executionReceipt": "执行凭证",
    "sourceLawAndRuleLineage": "法律来源与规则沿袭",
    "reviewerDisposition": "审阅处理",
    "leaveUnresolved": "保持未解决",
    "requestMaterial": "请求补充材料",
    "requestedMaterial": "所需材料",
    "advisoryNote": "审阅意见",
    "nativeAdvisoryNote": "原生审阅意见",
    "saveDevelopmentReview": "保存开发审阅",
    "savedReview": "已保存的审阅",
    "reopenSavedReview": "重新打开已保存的审阅",
    "generateDevelopmentReport": "生成开发报告",
    "annotatedDocx": "带批注的 DOCX",
    "reopenSavedReport": "重新打开已保存的报告",
    "exportAnnotatedDocx": "导出带批注的 DOCX",
    "sourceGroundedReport": "基于来源的咨询报告",
    "sourceGroundedReportLimit": "模型辅助意见已记录；未经独立法律验证，未运行原生自动判定。",
    "downloadReportJson": "下载 JSON 报告",
    "reportJsonDownloaded": "已下载 JSON 报告",
    "signedInSelectTheRetainedTender": "已登录，请选择保留的招标审阅会话。",
    "retainedDocumentAndExactModelCatalog": "已加载保留的文档和对应模型目录。",
    "exactRuleProofUnavailableMissingConditions": "暂无法关联确切的规则执行依据。缺失条件不会被推断。",
    "applicabilityNotYetEstablished": "暂无法完成适用性判断"
  }
}

const WARNING = 'DEVELOPMENT / NOT LEGALLY CERTIFIED'
const stack = { display: 'grid', gridTemplateColumns: 'minmax(0,1fr)', minWidth: 0, gap: 12 }
const mono = { fontFamily: 'var(--font-mono)', fontSize: 11, overflowWrap: 'anywhere' }
const quoteStyle = { whiteSpace: 'pre-wrap', lineHeight: 1.7, margin: 0, overflowWrap: 'anywhere' }
const pin = (kind, value, prefix) => ({
  artifact_kind: kind, artifact_ref: value[prefix + '_ref'], artifact_hash: value[prefix + '_hash']
})
const sameSubject = (a, b) => a?.evidence_ref === b?.evidence_ref && a?.selector_hash === b?.selector_hash

function selectTenderContinuation(context, item) {
  const nativeScope = item?.native_scope
  if (context?.status !== 'READY' || nativeScope?.kind !== 'DOCX_BODY_PARAGRAPH_RANGE'
      || !Number.isSafeInteger(nativeScope.start) || nativeScope.start < 1 || nativeScope.start !== nativeScope.end) return null
  const options = (context.clause_decision_bases ?? []).flatMap(({ basis, same_session_continuation: selection }) => {
    if (selection?.mode !== 'TENDER_SAME_SESSION_CONTINUATION'
        || selection.cursor_ref !== context.cursor_ref
        || selection.expected_material_context_revision !== context.material_context_revision
        || selection.continuation_basis_pin?.artifact_kind !== 'semantic_continuation_basis'
        || selection.continuation_basis_pin.artifact_ref !== basis?.artifact_ref
        || selection.continuation_basis_pin.artifact_hash !== basis?.artifact_hash
        || selection.context_graph?.artifact_kind !== 'context_graph'
        || selection.bounds?.max_candidates !== 1
        || selection.assertion_ids?.length !== 1
        || selection.assertion_ids[0] !== 'paragraph:' + nativeScope.start) return []
    return [selection]
  })
  return options.length === 1 ? options[0] : null
}
const REVIEW_ACTIONS = new Set([
  'RECORD_CONCERN', 'PROPOSE_CHANGE', 'REQUEST_MATERIAL',
  'LEAVE_UNRESOLVED', 'NO_CONCERN_RAISED_IN_SCOPE'
])
export function buildTenderReviewRecordCommand(context, subject, values) {
  const { action, requestId, userNote = '', proposedReplacement = '', requestedMaterial = '', expectedHeadPin = null } = values
  if (!context?.target_artifact_pin || !context?.preparation_pin ||
      typeof context.cursor_ref !== 'string' || !Number.isInteger(context.material_context_revision)) {
    throw Error('Choose the current prepared Tender document before saving a review.')
  }
  if (subject?.kind !== 'SOURCE_OCCURRENCE' || typeof subject.evidence_ref !== 'string' ||
      typeof subject.selector_hash !== 'string') {
    throw Error('Select an exact source occurrence before saving a review.')
  }
  if (!REVIEW_ACTIONS.has(action)) throw Error('Choose a supported review disposition.')
  if (typeof requestId !== 'string' || !requestId.trim()) throw Error('A review request id is required.')
  if (typeof userNote !== 'string' || userNote.length > 20000 ||
      typeof proposedReplacement !== 'string' || proposedReplacement.length > 20000 ||
      typeof requestedMaterial !== 'string' || requestedMaterial.length > 2000) {
    throw Error('Review text exceeds its supported size.')
  }
  if (action === 'PROPOSE_CHANGE' && !proposedReplacement.trim()) throw Error('Enter proposed replacement text.')
  if (action === 'REQUEST_MATERIAL' && !requestedMaterial.trim()) throw Error('Name the requested material.')
  return {
    request_id: requestId, idempotency_key: requestId,
    expected_material_context_revision: context.material_context_revision,
    cursor_ref: context.cursor_ref, target_artifact_pin: context.target_artifact_pin,
    preparation_pin: context.preparation_pin, subject, expected_head_pin: expectedHeadPin,
    status: 'RECORDED', action, user_note: userNote,
    proposed_replacement: proposedReplacement, requested_material: requestedMaterial
  }
}
const field = (title, control) => h('label', { style: { ...stack, gap: 8 } }, h('span', null, title), control)
const select = (label, value, options, onChange, disabled) => h(Select, { value, onValueChange: onChange, disabled },
  h(SelectTrigger, { 'aria-label': label, style: { minWidth: 0, maxWidth: '100%', whiteSpace: 'normal', overflowWrap: 'anywhere' } }, h(SelectValue, { placeholder: label })),
  h(SelectContent, null, ...options.map(([id, text]) => h(SelectItem, { key: id, value: id }, text))))
const json = value => JSON.stringify(value, null, 2)
const weightValue = (facts, ref) => {
  try {
    const value = JSON.parse(facts)?.[ref]
    return Number.isInteger(value) ? value : ''
  } catch {
    return ''
  }
}

function DecisionIntentEvidence({ materials, candidates, entries, updateEntries }) {
  const t = usePluginI18n('tender_journey')
  const [selected, setSelected] = useState('')
  const [query, setQuery] = useState('')
  const [role, setRole] = useState('OBJECTIVE')
  const [interpretation, setInterpretation] = useState('')
  const [queued, setQueued] = useState([])
  const roles = [['OBJECTIVE', t('intentObjective')], ['PREFERENCE', t('intentPreference')],
    ['ASSUMPTION', t('intentAssumption')], ['POTENTIAL_CONSTRAINT', t('intentPotentialConstraint')]]
  const keyOf = citation => citation.preparation_pin.artifact_hash + ':' + citation.subject.evidence_ref
  const existing = entries.find(entry => keyOf(entry.citation) === selected)
  const passages = (materials ?? [])
    .filter(material => material.access_state === 'AVAILABLE')
    .flatMap(material => material.provisions
      .filter(citation => citation.preparation_purpose === 'DESIGN_SOURCE')
      .map(citation => ({
        citation,
        name: material.original_name,
        id: keyOf(citation),
      })))
  const suggestedRoles = new Map((candidates ?? []).map(candidate =>
    [candidate.preparation_hash + ':' + candidate.evidence_ref, candidate.role]))
  const passage = passages.find(({ id }) => id === selected)?.citation
  const availableKeys = new Set(passages.map(({ id }) => id))
  const ready = queued.filter(entry => availableKeys.has(keyOf(entry.citation)))
  const readyKeys = new Set(ready.map(entry => keyOf(entry.citation)))
  const unaffected = entries.filter(entry => !readyKeys.has(keyOf(entry.citation)))
  const occupied = new Set([...entries.map(entry => keyOf(entry.citation)), ...readyKeys])
  const term = query.trim().toLocaleLowerCase()
  const matching = passages.filter(({ name, citation }) =>
    `${name} ${citation.exact_quote}`.toLocaleLowerCase().includes(term))
  return h('details', { 'data-testid': 'native-tender-intent-evidence' },
    h('summary', null, t('decisionIntentEvidence')),
    passages.length === 0 ? h('p', null, t('noDesignReference')) : h('div', { style: stack },
      h(Input, { 'aria-label': t('findIntentEvidence'), value: query,
        onChange: event => { setQuery(event.target.value); setSelected('') } }),
      matching.length === 0 ? h('p', { role: 'status' }, t('noIntentPassages')) :
        select(t('selectIntentPassage'), selected, matching.map(({ id, name, citation }) => {
          const start = Math.max(0, citation.exact_quote.toLocaleLowerCase().indexOf(term) - 24)
          const suggested = roles.find(([value]) => value === suggestedRoles.get(id))?.[1]
          const prefix = suggested ? `${t('suggestedIntentRole')}: ${suggested} · ` : ''
          return [id, `${prefix}${name} · ${start ? '…' : ''}${citation.exact_quote.slice(start, start + 100)}`]
        }), id => {
          const entry = ready.find(row => keyOf(row.citation) === id) ?? entries.find(row => keyOf(row.citation) === id)
          setSelected(id)
          setRole(entry?.role ?? suggestedRoles.get(id) ?? 'OBJECTIVE')
          setInterpretation(entry?.interpretation ?? '')
        }, false),
      passage && h('div', { style: stack },
        h('blockquote', { style: quoteStyle }, passage.exact_quote),
        !existing && h('p', null, t('intentAwaitingConfirmation')),
        updateEntries && h('div', { style: stack },
          select(t('intentRole'), role, roles, setRole, false),
          h(Textarea, { 'aria-label': t('intentInterpretation'), value: interpretation, maxLength: 1000,
            onChange: event => setInterpretation(event.target.value) }),
          h(Button, { type: 'button', disabled: !interpretation.trim() || (!occupied.has(selected) && occupied.size >= 12),
            onClick: () => setQueued([
              ...ready.filter(row => keyOf(row.citation) !== selected),
              { role, interpretation: interpretation.trim(), citation: passage },
            ]) }, t('queueIntent'))),
        h('details', null, h('summary', null, t('documentOccurrenceAndExactAnchor')),
          h('pre', { style: { ...mono, whiteSpace: 'pre-wrap' } }, json({
            source: passage.source_identity.originalName, preparation: passage.preparation_pin,
            subject: passage.subject, location: passage.resolved_location,
          }))))),
    updateEntries && ready.length > 0 && h('div', { style: stack },
      h('ul', { 'aria-label': t('queuedIntent') }, ready.map(entry =>
        h('li', { key: keyOf(entry.citation) },
          `${roles.find(([value]) => entry.role === value)?.[1]} · ${entry.interpretation} · ${entry.citation.source_identity.originalName}`,
          h(Button, { type: 'button', variant: 'ghost',
            onClick: () => setQueued(ready.filter(row => row !== entry)) }, t('removeQueuedIntent'))))),
      h(Button, { type: 'button', disabled: unaffected.length + ready.length > 12, onClick: () => {
        updateEntries([...unaffected, ...ready])
        setQueued([])
      } }, t('confirmIntent'))),
    entries.length > 0 && h('ul', null, entries.map(entry =>
      h('li', { key: keyOf(entry.citation) },
        `${roles.find(([value]) => entry.role === value)?.[1]} · ${entry.interpretation} · ${entry.citation.source_identity.originalName}`,
        updateEntries && h(Button, { type: 'button', variant: 'ghost',
          onClick: () => updateEntries(entries.filter(row => row !== entry)) }, t('removeIntent'))))),
  )
}

function ScenarioComparison({ scenarios, request, addScenarioToChat }) {
  const t = usePluginI18n('tender_journey')
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [stale, setStale] = useState(false)
  const [command, setCommand] = useState(null)
  const [history, setHistory] = useState(null)
  const [saved, setSaved] = useState(null)
  const [choice, setChoice] = useState('')
  const choiceGroup = useId()
  const [rationale, setRationale] = useState('')
  const requestId = useRef('')
  const [busy, setBusy] = useState(false)
  const current = useRef(0)
  useEffect(() => () => { current.current += 1 }, [])
  const [basisRef, setBasisRef] = useState('')
  const refOf = entry => entry.citation.subject.evidence_ref
  const groups = new Map()
  for (const row of scenarios) {
    const selection = row.weighted_scenario?.selection
    const rowObjectives = (row.decision_intent ?? []).filter(entry => entry.role === 'OBJECTIVE')
    if (!selection || rowObjectives.length < 2) continue
    const key = JSON.stringify([
      row.subject?.evidence_ref, row.subject?.selector_hash, row.model_binding.binding_hash,
      selection.rule_id, selection.price_fact_ref, selection.second_fact_ref,
      rowObjectives.map(entry => JSON.stringify([refOf(entry), entry.interpretation])).sort(),
    ])
    const group = groups.get(key) ?? []
    group.push(row)
    groups.set(key, group)
  }
  const eligibleGroups = [...groups.values()].filter(group => group.length >= 2)
  const group = eligibleGroups.find(rows => rows[0].preview_hash === basisRef) ?? eligibleGroups[0]
  const basis = group?.[0]
  const objectives = (basis?.decision_intent ?? []).filter(entry => entry.role === 'OBJECTIVE').slice(0, 6)
  const preferences = (basis?.decision_intent ?? []).filter(entry => entry.role === 'PREFERENCE')
  const alternatives = group?.slice(0, 24) ?? []
  const labelOf = row => {
    const { price_fact_ref, second_fact_ref } = row.weighted_scenario.selection
    const facts = row.observed_facts.facts
    return `${facts[price_fact_ref]} / ${facts[second_fact_ref]} bp · ${row.preview_hash.slice(-10)}`
  }
  const labels = {
    NONDOMINATED: 'compareNondominated', DOMINATED: 'compareDominated',
    INFEASIBLE_IN_SLICE: 'compareInfeasible', UNRESOLVED_FEASIBILITY: 'compareUnresolved',
    MISSING_OBJECTIVE_VALUES: 'compareMissing',
  }

  async function compare(event) {
    event.preventDefault()
    if (busy) return
    const input = new FormData(event.currentTarget)
    const selected = new Set(input.getAll('scenario'))
    const preference = input.get('preference')
    const priority = input.get('priority')
    setResult(null)
    if (selected.size < 2) { setError('compareSelectTwo'); return }
    if (Boolean(preference) !== Boolean(priority)) { setError('compareSelectPriority'); return }
    const generation = ++current.current
    setError('')
    setBusy(true)
    try {
      const comparison = {
        objectives: objectives.map((axis, index) => ({
          evidence_ref: refOf(axis), unit: input.get('unit-' + index), direction: input.get('direction-' + index),
          assessment_basis: input.get('basis-' + index),
        })),
        alternatives: alternatives.filter(row => selected.has(row.preview_hash)).map(row => ({
          scenario: pin('tender_dev_preview', row, 'preview'),
          values: Object.fromEntries(objectives.map((axis, index) => {
            const value = input.get('value-' + row.preview_hash + '-' + index)
            return [refOf(axis), value === '' || value === null ? null : Number(value)]
          })),
        })),
        ...(preference && priority ? { priority: { preference_evidence_ref: preference, objective_evidence_ref: priority } } : {}),
      }
      const response = await request('/compare-scenarios', { method: 'POST', body: comparison })
      if (generation === current.current) {
        setResult(response)
        setStale(false)
        setCommand(comparison)
        setSaved(null)
        setChoice('')
        setRationale('')
        requestId.current = ''
      }
    } catch {
      if (generation === current.current) setError('compareFailed')
    } finally {
      if (generation === current.current) setBusy(false)
    }
  }

  async function selectPriority(objectiveRef, preferenceRef) {
    if (!command || busy) return
    const generation = ++current.current
    const updated = { ...command, priority: { preference_evidence_ref: preferenceRef, objective_evidence_ref: objectiveRef } }
    setBusy(true)
    setError('')
    try {
      const response = await request('/compare-scenarios', { method: 'POST', body: updated })
      if (generation === current.current) {
        setResult(response)
        setCommand(updated)
        setChoice('')
        setRationale('')
        requestId.current = ''
      }
    } catch {
      if (generation === current.current) setError('compareFailed')
    } finally {
      if (generation === current.current) setBusy(false)
    }
  }

  async function savedAction(kind, exact) {
    if (busy) return
    const generation = ++current.current
    setBusy(true)
    setError('')
    try {
      if (kind === 'history') {
        const rows = await request('/saved-comparisons')
        if (generation === current.current) setHistory(rows)
        return
      }
      let value
      if (exact) {
        value = await request('/reopen-comparison', { method: 'POST', body: exact })
        if (value.comparison_ref !== exact.artifact_ref || value.comparison_hash !== exact.artifact_hash)
          throw new Error('COMPARISON_PIN_MISMATCH')
      } else {
        const selected = result?.alternatives.find(row => row.scenario.artifact_hash === choice)?.scenario
        if (!command || !selected || !rationale.trim()) return
        requestId.current ||= crypto.randomUUID()
        value = await request('/save-comparison', { method: 'POST', body: {
          comparison: command, expected_comparison_hash: result.comparison_hash,
          selected, rationale: rationale.trim(), request_id: requestId.current,
        } })
      }
      if (generation !== current.current) return
      setSaved(value)
      setStale(false)
      setResult(value.result)
      setChoice('')
      setRationale('')
      setCommand(null)
      if (!exact) setHistory(rows => [{
        pin: pin('tender_scenario_comparison', value, 'comparison'), selected: value.choice.selected,
      }, ...(rows ?? []).filter(row => row.pin.artifact_hash !== value.comparison_hash)])
    } catch {
      if (generation === current.current) setError('compareSaveFailed')
    } finally {
      if (generation === current.current) setBusy(false)
    }
  }

  return h('details', { 'data-testid': 'native-tender-scenario-comparison' },
    h('summary', null, t('compareSavedAlternatives')),
    eligibleGroups.length > 1 && select(t('comparisonBasisGroup'), basis?.preview_hash,
      eligibleGroups.map(([first]) => [first.preview_hash,
        first.decision_intent.filter(entry => entry.role === 'OBJECTIVE').map(entry => entry.interpretation).join(' · ')
          + ' · ' + first.preview_hash.slice(-10)]), value => {
        setBasisRef(value); setResult(null); setSaved(null); setCommand(null); setStale(false); setError('')
      }, busy),
    alternatives.length < 2 ? h('p', null, t('compareNeedScenarios')) :
      h('form', { key: basis?.preview_hash, style: stack, onSubmit: compare, onChange: () => { if (result) setStale(true); setResult(null); setSaved(null); setCommand(null); setError('') } },
        h('p', null, t('compareScope')),
        h('fieldset', { disabled: busy, style: stack },
          ...objectives.map((axis, index) => h('fieldset', { key: refOf(axis), style: stack },
            h('legend', null, axis.interpretation),
            field(t('compareUnit'), h(Input, { name: 'unit-' + index, required: true, maxLength: 80 })),
            field(t('compareDirection'), h('select', { name: 'direction-' + index },
              h('option', { value: 'MAXIMIZE' }, t('compareMax')), h('option', { value: 'MINIMIZE' }, t('compareMin')))),
            field(t('compareBasis'), h(Input, { name: 'basis-' + index, required: true, maxLength: 1000 })))),
          ...alternatives.map(row => h('fieldset', { key: row.preview_hash, style: stack },
            h('legend', null, h('label', null, h('input', { type: 'checkbox', name: 'scenario', value: row.preview_hash }), ' ', labelOf(row))),
            ...objectives.map((axis, index) => h('div', { key: refOf(axis) },
              field(axis.interpretation, h(Input, {
                name: 'value-' + row.preview_hash + '-' + index, type: 'number', step: 1,
                min: -Number.MAX_SAFE_INTEGER, max: Number.MAX_SAFE_INTEGER,
              })))))),
          preferences.length > 0 && field(t('comparePreference'), h('select', { name: 'preference' },
            h('option', { value: '' }, t('compareNone')),
            ...preferences.map(entry => h('option', { value: refOf(entry), key: refOf(entry) }, entry.interpretation)))),
          preferences.length > 0 && field(t('comparePriority'), h('select', { name: 'priority' },
            h('option', { value: '' }, t('compareNone')),
            ...objectives.map(entry => h('option', { value: refOf(entry), key: refOf(entry) }, entry.interpretation)))),
          h(Button, { type: 'submit' }, t(busy ? 'working' : 'compareAlternatives')))),
    h('div', { style: stack },
      h(Button, { type: 'button', disabled: busy, onClick: () => savedAction('history') }, t('loadComparisons')),
      history?.length === 0 && h('p', null, t('noSavedComparisons')),
      ...(history ?? []).map(row => h(Button, {
        type: 'button', key: row.pin.artifact_hash, disabled: busy, onClick: () => savedAction('reopen', row.pin),
      }, t('reopenComparison') + ' · ' + row.selected.artifact_hash.slice(-10) + ' · ' + row.pin.artifact_hash.slice(-10)))),
        error && h('p', { role: 'alert' }, t(error)),
        h(pluginSdk.PendingComparison, { pending: stale }, t('comparisonStale')),
        result && h('div', { role: 'status' },
          result.priority_options && h('div', { style: stack },
            h('p', null, t(result.priority_options.preference_evidence_refs.length ? 'comparePriorityQuestion' : 'compareConditionalPriority')),
            h('ul', null, result.priority_options.options.map(option =>
              h('li', { key: option.objective_evidence_ref },
                result.objectives.find(objective => objective.evidence_ref === option.objective_evidence_ref)?.confirmed_intent.interpretation,
                ' · ', option.recommended.map(pin => {
                  const row = alternatives.find(candidate => candidate.preview_hash === pin.artifact_hash)
                  return row ? labelOf(row) : pin.artifact_hash
                }).join(', '),
                command && result.priority_options.preference_evidence_refs.length === 1 &&
                  h(Button, { type: 'button', disabled: busy,
                    onClick: () => selectPriority(option.objective_evidence_ref, result.priority_options.preference_evidence_refs[0]) },
                  t('applyComparisonPriority')))))),
          result.status === 'INCOMPLETE' && h('p', null, t('compareIncomplete')),
          result.status === 'NO_FEASIBLE_ALTERNATIVE' && h('p', null, t('comparisonNoFeasible')),
          h('details', null, h('summary', null, t('comparisonEvidence')),
            h('ul', null, result.objectives.map(objective => h('li', { key: objective.evidence_ref },
              objective.confirmed_intent.interpretation + ' · ' + objective.assessment_basis + ' · '
                + objective.confirmed_intent.citation.source_identity.originalName,
              h('code', { style: { ...mono, display: 'block' } }, objective.evidence_ref))))),
          !result.alternatives.some(row => row.status === 'NONDOMINATED') && h('p', null, t('comparisonEmptyFrontier')),
          h('div', { role: 'region', 'aria-label': t('objectiveTradeoffs'), tabIndex: 0, style: { maxWidth: '100%', overflowX: 'auto' } },
            h('table', { style: { width: '100%', textAlign: 'left' } },
              h('caption', { style: { textAlign: 'left', fontWeight: 600 } }, t('objectiveTradeoffs')),
              h('thead', null, h('tr', null,
                h('th', { scope: 'col' }, t('comparisonDecisionValues')),
                ...result.objectives.map(objective => h('th', { scope: 'col', key: objective.evidence_ref },
                  objective.confirmed_intent.interpretation,
                  h('div', { style: { fontWeight: 'normal' } },
                    t(objective.direction === 'MINIMIZE' ? 'compareMin' : 'compareMax') + ' · ' + objective.unit))),
                h('th', { scope: 'col' }, t('comparisonStatus')))),
              h('tbody', null, result.alternatives.map(row => {
                const hash = row.scenario.artifact_hash
                const selectable = command && ['NONDOMINATED', 'DOMINATED'].includes(row.status)
                const wasSaved = saved?.choice.selected.artifact_hash === hash
                const missingObjectives = row.status === 'MISSING_OBJECTIVE_VALUES'
                  ? result.objectives.filter(objective => row.values[objective.evidence_ref] == null)
                  : []
                return h('tr', { key: hash },
                  h('th', { scope: 'row', style: { fontWeight: 'normal', ...quoteStyle } },
                    ...Object.entries(row.allocation_basis_points).map(([axis, value]) =>
                      h('div', { key: axis }, axis + ' · ' + value + ' ' + t('comparisonBasisPoints'))),
                    selectable
                      ? h('label', { style: { display: 'flex', gap: 8, alignItems: 'center' } },
                        h('input', { type: 'radio', name: choiceGroup, checked: choice === hash, disabled: busy,
                          onChange: () => { setChoice(hash); requestId.current = '' } }),
                        t('chooseScenario'), h('code', null, hash.slice(-10)))
                      : h('code', null, hash.slice(-10)),
                    wasSaved && h('div', null, t('savedChoice'))),
                  ...result.objectives.map(objective => h('td', { key: objective.evidence_ref },
                    row.values[objective.evidence_ref] ?? t('compareMissing'))),
                  h('td', null, t(labels[row.status]),
                    row.status === 'UNRESOLVED_FEASIBILITY' && h('div', null, t('comparisonInspectApplicability')),
                    missingObjectives.length > 0 && h('div', null, t('comparisonAssessObjective') + ' · '
                      + missingObjectives.map(objective => objective.confirmed_intent.interpretation).join(', ')),
                    result.recommended.some(pin => pin.artifact_hash === row.scenario.artifact_hash)
                      && h('div', null, t('compareRecommended'))))
              })))),
          h('code', { style: mono }, result.comparison_hash)),
    saved && h('p', { role: 'status' },
      t('savedChoice') + ' · ' + saved.choice.selected.artifact_hash.slice(-10) + ' · ' + saved.choice.rationale,
      h('code', { style: { ...mono, display: 'block' } }, saved.comparison_hash)),
    saved && addScenarioToChat && h(Button, { type: 'button', disabled: busy,
      onClick: () => addScenarioToChat(saved.choice.selected) }, t('addSavedChoiceToChat')),
    result && command && h('div', { style: stack },
      field(t('choiceReason'), h(Input, { 'aria-label': t('choiceReason'), disabled: busy, maxLength: 2000,
        value: rationale, onChange: event => { setRationale(event.target.value); requestId.current = '' } })),
      h(Button, { type: 'button', disabled: busy || !choice || !rationale.trim(),
        onClick: () => savedAction('save') }, t('saveComparison'))))

}

function WeightedRegion({ preview }) {
  const t = usePluginI18n('tender_journey')
  const scenario = preview.weighted_scenario
  const facts = preview.observed_facts.facts
  const price = facts[scenario.selection.price_fact_ref]
  const second = facts[scenario.selection.second_fact_ref]
  const percent = bp => Number.isFinite(bp) ? `${bp / 100}%` : t('weightedUnknown')
  const applicability = {
    TRUE: 'weightedApplies', FALSE: 'weightedDoesNotApply', NOT_APPLICABLE: 'weightedNA',
    UNKNOWN: 'weightedEvidenceUnknown', STRUCTURAL_UNKNOWN: 'weightedModelUnknown', CONFLICT: 'weightedConflict'
  }[scenario.applicability]
  const polygon = scenario.vertices?.map(([x, y]) => `${percent(x)} ${percent(10000 - y)}`).join(', ')
  const pointInChart = Number.isFinite(price) && Number.isFinite(second) && price >= 0 && price <= 10000 && second >= 0 && second <= 10000
  return h('section', { style: stack, 'aria-label': t('weightedResult') },
    h('h3', null, t('weightedResult')),
    h('p', { role: 'status' }, t(scenario.accepted === null ? 'weightedUnavailable'
      : scenario.accepted ? 'weightedInside' : 'weightedOutside')),
    h('p', null, t('weightedApplicability') + ' · ' + t(applicability ?? 'weightedUnknown')),
    h('p', null, `${t('weightedPrice')} ${percent(price)} · ${t('weightedSecond')} ${percent(second)} · ${t('weightedResidual')} ${percent(scenario.residual_bp)}`),
    polygon && h('div', {
      role: 'img', 'aria-label': t('weightedChart'),
      style: { position: 'relative', height: 150, maxWidth: 360, borderInlineStart: '1px solid currentColor', borderBlockEnd: '1px solid currentColor' },
    },
    h('div', { style: { position: 'absolute', inset: 0, background: 'currentColor', opacity: 0.18, clipPath: `polygon(${polygon})` } }),
    pointInChart && h('span', { style: { position: 'absolute', left: percent(price), bottom: percent(second), borderRadius: '50%', background: 'currentColor', width: 8, height: 8, transform: 'translate(-50%, 50%)' } })),
    h('small', null, scenario.reason_code),
    h('details', null,
      h('summary', null, t('weightedAssurance')),
      h('p', null, t('weightedTheorem')),
      h('code', null, 'GovernedWhatIf.liftAllocation_exact'),
      h('p', null, t('weightedConformance'))))
}

function MissingBasis({ projection }) {
  const t = usePluginI18n('tender_journey')
  if (!projection || projection.status !== 'LINKED') return h('p', { role: 'status' },
    t('exactRuleProofUnavailableMissingConditions'))
  const reasonText = { RULE_CONDITIONS_SATISFIED: t('conditionsSatisfied'), QUALIFIED_INPUT_NOT_ESTABLISHED: t('qualificationMissing'), MISSING_MATERIAL_INPUT: t('inputMissing'), UNSUPPORTED_SEMANTICS: t('unsupportedSemantics'), RULE_CONDITIONS_NOT_SATISFIED: t('conditionUnsatisfied'), EXPLICIT_EXCEPTION_APPLIES: t('exceptionSatisfied') }
  const count = projection.rules.reduce((n, r) => n + r.conditions.length, 0)
  return h('section', { 'data-testid': 'native-tender-missing-basis' },
    count > 0 && h('h3', null, t('applicabilityNotYetEstablished')),
    count > 0 && h('p', null, t('linkedConditions', count)),
    ...projection.rules.map(rule => h('section', { key: rule.rule_id },
      h('p', null, reasonText[rule.reason_code] || t('ruleOutcome', rule.outcome)),
      h('details', null, h('summary', null, t('ruleProof')), h('pre', { style: { whiteSpace: 'pre-wrap', overflowWrap: 'anywhere' } }, json({ ...rule, conditions: undefined }))),
      rule.jointly_required && rule.conditions.length > 0 && h('p', null, t('jointRequirements')),
      h('ol', null, ...rule.conditions.map(condition => h('li', { key: condition.predicate_id },
        h('p', null, `${condition.definition} · ${condition.observed_state}`),
        h('p', null, condition.effect), h('p', null, condition.recommended_evidence),
        ...condition.sources.map(source => h('details', { key: source.evidence.evidenceRef },
          h('summary', null, `${source.identity.originalName} · ${rule.source_version.includes('sha256:') ? t('frozenSource') : rule.source_version} · ${rule.source_role}`),
          h('blockquote', { style: { whiteSpace: 'pre-wrap' } }, source.evidence.selector.exactQuote),
          h('pre', { style: { whiteSpace: 'pre-wrap', overflowWrap: 'anywhere' } }, JSON.stringify({ source, check: condition.check, proof: rule.proof }, null, 2))))))))))
}

const officeViewerConfig = {
  configured: true,
  provider: 'open-source-unified',
  state: 'ready',
  engine: 'flyfish-preset-office',
  pinnedVersion: '@file-viewer/react@2.3.0 + @file-viewer/preset-office@2.3.3',
}

function TenderDocumentCanvas({ context, item, session, request, scopeKey, onEvidenceReady, t }) {
  const { renderedMode } = useTheme()
  const [resolution, setResolution] = useState(null)
  const {
    source_identity_ref: sourceIdentityRef, source_hash: sourceHash,
    source_identity: source, media_type: mediaType, document_name: documentName,
    material_context_revision: revision, report_pin: reportPin,
  } = context
  const contentUrl = '/prepared-source?session_ref=' + encodeURIComponent(session)
  const presentation = useMemo(() => source ? {
    sourceIdentityRef: source.sourceIdentityRef, documentName, contentUrl, readOnly: true,
    source: {
      sourceIdentityRef: source.sourceIdentityRef,
      tenantId: source.organizationId,
      workspaceId: source.workspaceId,
      sourceHash: source.sourceHash,
      sourceVersion: source.sourceVersion,
      mediaType: source.mediaType,
    },
  } : null, [documentName, contentUrl, source])
  const loadDocumentBytes = useCallback(async (_presentation, signal) => {
    signal.throwIfAborted()
    const result = await request(contentUrl, {
      method: 'POST',
      body: {
        material_context_revision: revision,
        source_identity_ref: sourceIdentityRef,
        source_hash: sourceHash,
        ...(reportPin && { report_pin: reportPin }),
      },
    })
    signal.throwIfAborted()
    if (result.source_hash !== sourceHash || result.media_type !== mediaType || result.filename !== documentName) {
      return { kind: 'error', code: 'SOURCE_CHANGED', message: t('documentCanvasUnavailable') }
    }
    const bytes = Uint8Array.from(atob(result.content_base64), character => character.charCodeAt(0))
    return { kind: 'ready', blob: new Blob([bytes], { type: mediaType }), filename: documentName, mediaType }
  }, [request, contentUrl, revision, reportPin, sourceIdentityRef, sourceHash, mediaType, documentName, t])
  const reportResolution = useCallback(status => {
    setResolution(status)
    if (status) onEvidenceReady()
  }, [onEvidenceReady])
  if (!OfficeDocumentRendererSlot || !source) return h('p', { role: 'status' }, t('documentCanvasUnavailable'))
  const evidenceRef = item?.subject.evidence_ref
  return h('div', { style: { minWidth: 0 } }, h(OfficeDocumentRendererSlot, {
    presentation, viewerConfig: officeViewerConfig, loadDocumentBytes,
    authorizationScopeKey: JSON.stringify([scopeKey, session, revision, reportPin]),
    zh: t('documentCanvasLanguage') === 'zh', theme: renderedMode,
    pdfAssetBaseUrl: '/', sameOriginViolation: false,
    selectedEvidenceRef: evidenceRef, selectedAnchorRef: evidenceRef,
    selectedText: item?.exact_quote, presentationLocation: item?.resolved_location,
    onResolutionStatusChange: reportResolution,
  }), h('div', { role: 'status' }, resolution))
}

const contextQuestionKey = (session, context, item) =>
  JSON.stringify([session, context?.source_hash, item.subject.evidence_ref])

let pendingReviewReturn = null

function TenderPage({ rest, view: initialView = 'review' }) {
  const [view, setView] = useState(initialView)
  const t = usePluginI18n('tender_journey')
  const profile = useValue(host.state.profile)
  const connectionId = useValue(host.state.connectionId)
  const gateway = useValue(host.state.gateway)
  const [managed, setManaged] = useState(false)
  const [cloudOrigin, setCloudOrigin] = useState('')
  const [connection, setConnection] = useState(null)
  const [data, setData] = useState(null)
  const [catalogReadback, setCatalogReadback] = useState(null)
  const [scenarioHistory, setScenarioHistory] = useState(null)
  const [scenarioBaseline, setScenarioBaseline] = useState(null)
  const [session, setSession] = useState('')
  const [search, setSearch] = useState('')
  const [item, setItem] = useState(null)
  const [modelRef, setModelRef] = useState('')
  const [facts, setFacts] = useState('{}')
  const [scenarioRule, setScenarioRule] = useState('')
  const [secondWeight, setSecondWeight] = useState('')
  const [kind, setKind] = useState('MANUAL_SOURCE_OBSERVATIONS')
  const [basis, setBasis] = useState('')
  const [evaluation, setEvaluation] = useState(null)
  const [decisionIntent, setDecisionIntent] = useState([])
  const [note, setNote] = useState('')
  const [disposition, setDisposition] = useState('LEAVE_UNRESOLVED')
  const [requestedMaterial, setRequestedMaterial] = useState('')
  const [record, setRecord] = useState(null)
  const [proposalText, setProposalText] = useState('')
  const [reviewRole, setReviewRole] = useState('author')
  const [revisionBasis, setRevisionBasis] = useState(null)
  const [priorProposals, setPriorProposals] = useState(null)
  const [questions, setQuestions] = useState({})
  const focusedQuestionSend = useRef(new Set())
  const questionKey = item && contextQuestionKey(session, data?.context, item)
  const question = questionKey ? questions[questionKey] : null
  const proposalRequest = useRef(null)
  const [combinedQuestion, setCombinedQuestion] = useState('')
  const [selectedContributions, setSelectedContributions] = useState(null)
  const [combinedAnswer, setCombinedAnswer] = useState(null)
  const combineRequest = useRef(null)
  const [firstReviewParents, setFirstReviewParents] = useState(null)
  const [documentRange, setDocumentRange] = useState({ start: '', end: '' })
  const clauseReviewRequests = useRef([])
  const clauseRequest = useRef(null)
  const [report, setReport] = useState(null)
  const [priorReports, setPriorReports] = useState(null)
  const [reportSource, setReportSource] = useState(null)
  const [publishedPack, setPublishedPack] = useState(null)
  const [includedReadback, setIncludedReadback] = useState(null)
  const [admittedReadback, setAdmittedReadback] = useState(null)
  const [publishedReleaseRef, setPublishedReleaseRef] = useState('')
  const [nativeExecution, setNativeExecution] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [status, setStatus] = useState('')
  const generation = useRef(0)
  const page = useRef(null)
  const returnPosition = useRef(null)
  const evidencePane = useRef(null)
  const sourcePane = useRef(null)
  const reportPane = useRef(null)
  const context = data?.context
  const includedPack = context?.included_law_pack ?? includedReadback
  const reportAdvisory = report?.admitted_advisory
  const reportRelease = reportAdvisory?.release_pin
  const citedTarget = reportAdvisory?.target_evidence
  const historicalSource = report && reportSource?.report_pin?.artifact_hash === report.report_hash ? reportSource : null
  const displayedSource = historicalSource ?? context
  const hasCitedOccurrence = Boolean(citedTarget?.resolved_location &&
    citedTarget.evidence?.evidenceRef && citedTarget.evidence.evidenceRef === citedTarget.subject?.evidence_ref &&
    citedTarget.evidence?.sourceIdentityRef === report.source_identity_ref &&
    citedTarget.evidence?.selector?.exactQuote === citedTarget.exact_quote)
  const citedSourceMatches = Boolean(displayedSource && hasCitedOccurrence &&
    report.source_identity_ref === displayedSource.source_identity_ref && report.source_hash === displayedSource.source_hash &&
    ['target_artifact_pin', 'preparation_pin', 'canonical_source_ir_pin'].every(key => report[key] &&
      report[key].artifact_kind === displayedSource[key]?.artifact_kind &&
      report[key].artifact_ref === displayedSource[key]?.artifact_ref &&
      report[key].artifact_hash === displayedSource[key]?.artifact_hash))
  const otherIncludedVersion = reportRelease && includedPack?.status === 'AVAILABLE' &&
    (includedPack.release_pin.artifact_hash !== reportRelease.artifact_hash ||
      includedPack.release_pin.artifact_ref !== reportRelease.artifact_ref)
    ? includedPack : null
  const advisoryReleases = context?.admitted_advisory_releases ?? []
  const noEligibleLawPack = Array.isArray(context?.admitted_advisory_releases)
    && advisoryReleases.length === 0 && includedPack?.status !== 'AVAILABLE'
  const additionalPacks = admittedReadback?.items?.filter(({ pin }) =>
    pin.artifact_hash !== includedPack?.release_pin?.artifact_hash)
  const selectedRelease = advisoryReleases.find(release => release.pin.artifact_ref ===
    (publishedReleaseRef || (includedPack?.status === 'AVAILABLE' && includedPack.release_pin.artifact_ref)))
  const includedSelected = selectedRelease?.pin.artifact_hash === includedPack?.release_pin.artifact_hash
    && includedPack?.status === 'AVAILABLE'
  const verifiedPackage = selectedRelease && publishedPack?.release_pin.artifact_hash === selectedRelease.pin.artifact_hash
    ? publishedPack : null
  const model = data?.models.find(m => m.model_pin.artifact_ref === modelRef)
  const api = useTenderApi(cloudOrigin, managed, session, rest)

  const inspection = pluginSdk.useSourceInspection(
    JSON.stringify([connectionId, gateway, profile, session, report?.report_hash]),
    () => page.current,
  )
  const returnToReport = () => inspection.restore(() => {}, { fallback: () => reportPane.current })

  function clearReview() {
    returnPosition.current = null
    setDecisionIntent([])
    setScenarioBaseline(null)
    setData(null); setCatalogReadback(null); setScenarioHistory(null); setConnection(null); setSession(''); setItem(null); setEvaluation(null)
    setProposalText(''); proposalRequest.current = null
    setReviewRole('author')
    setRevisionBasis(null); setPriorProposals(null); setQuestions({})
    setRecord(null); setReport(null); setNote(''); setModelRef(''); setFacts('{}'); setBasis('')
    setPriorReports(null); setReportSource(null)
    setPublishedPack(null); setPublishedReleaseRef(''); setNativeExecution(null); setIncludedReadback(null); setAdmittedReadback(null)
    setKind('MANUAL_SOURCE_OBSERVATIONS'); setDisposition('LEAVE_UNRESOLVED'); setRequestedMaterial('')
    setSearch(''); setStatus('')
  }

  async function perform(action) {
    const token = ++generation.current
    setBusy(true); setError(''); setStatus('')
    try { await action(() => token === generation.current) }
    catch (e) { if (token === generation.current) {
      const message = String(e.message || e)
      if (/AUTHENTICATED_SCOPE_CHANGED|MANAGED_SIGN_IN_REQUIRED|account or workspace changed/.test(message)) clearReview()
      setError(message)
    } }
    finally { if (token === generation.current) setBusy(false) }
  }
  useEffect(() => {
    ++generation.current
    perform(async live => {
      if (!window.hermesDesktop) {
        const value = await rest('/managed-session')
        if (live()) {
          setCloudOrigin(window.location.origin)
          setConnection(value)
          setManaged(true)
        }
        return
      }
      const registry = await window.hermesDesktop.connections.list()
      const cloudSources = (registry.connections || []).filter(source => source.transport === 'semantier-workspace-http')
      const cloud = cloudSources.find(source => source.id === registry.primary)
        || cloudSources.find(source => source.id === registry.lastUsed)
        || (cloudSources.length === 1 ? cloudSources[0] : null)
      if (!cloud?.url) {
        if (live()) { setError(cloudSources.length > 1
          ? 'Select the Semantier Cloud account in Core Chat before opening Tender Workbench.'
          : 'Add Semantier Cloud from Core Chat to open Tender Workbench.') }
        return
      }
      const origin = new URL(cloud.url).origin
      if (live()) setCloudOrigin(origin)
      const identity = await window.hermesDesktop.workspace.identity(origin)
      if (!identity.authenticated || !live()) return
      const value = await window.hermesDesktop.workspace.tenderReview(origin, '/api/plugins/tender_journey/managed-session', 'GET')
      if (!live()) return
      setManaged(true)
      setConnection(value)
      const saved = pendingReviewReturn
      if (initialView !== 'review' || !saved) return
      pendingReviewReturn = null
      if (saved.origin !== origin || saved.scope.user_id !== value.scope?.user_id
        || saved.scope.organization_id !== value.scope?.organization_id
        || saved.scope.workspace_id !== value.scope?.workspace_id
        || !value.sessions.some(row => row.key === saved.session)) return
      const query = new URLSearchParams({ session_ref: saved.session })
      const restored = await window.hermesDesktop.workspace.tenderReview(
        origin, '/api/plugins/tender_journey/context?' + query, 'GET')
      if (!live() || restored.context.session_ref !== saved.sessionRef
        || restored.scope?.user_id !== saved.scope.user_id
        || restored.scope?.organization_id !== saved.scope.organization_id
        || restored.scope?.workspace_id !== saved.scope.workspace_id) return
      setSession(saved.session)
      setData(restored)
      if (restored.context.material_context_revision !== saved.materialRevision
        || restored.context.source_hash !== saved.sourceHash) return
      const selected = restored.context.source_items.find(row => sameSubject(row.subject, saved.subject))
      if (!selected) return
      setSearch(saved.search)
      chooseItem(selected, restored.context)
      setQuestions({ [contextQuestionKey(saved.session, restored.context, selected)]: saved.question })
      returnPosition.current = saved.evidenceTop
    })
    return () => { ++generation.current }
  }, [connectionId, gateway, profile])

  useEffect(() => {
    if (!item || returnPosition.current === null) return
    const selected = sourcePane.current?.querySelector('[data-testid="native-tender-sources"] [aria-pressed="true"]')
    const focusTarget = selected || sourcePane.current
    focusTarget?.focus({ preventScroll: true })
  }, [item])

  const restorePageScroll = useCallback(() => {
    if (returnPosition.current !== null && page.current && evidencePane.current) {
      // Keep the clause at the same viewport position after Flyfish reveals its range.
      const evidenceTop = evidencePane.current.getBoundingClientRect().top - page.current.getBoundingClientRect().top
      page.current.scrollTop += evidenceTop - returnPosition.current
      returnPosition.current = null
    }
  }, [])

  useEffect(() => {
    if (!cloudOrigin || !window.hermesDesktop) return
    return window.hermesDesktop.workspace.onIdentityChanged(origin => {
      if (new URL(origin).origin !== cloudOrigin) return
      const token = ++generation.current
      clearReview()
      setManaged(false)
      setConnection(null)
      setBusy(true)
      void (async () => {
        try {
          const identity = await window.hermesDesktop.workspace.identity(cloudOrigin)
          if (!identity.authenticated) return
          const value = await window.hermesDesktop.workspace.tenderReview(
            cloudOrigin, '/api/plugins/tender_journey/managed-session', 'GET')
          if (token === generation.current) {
            setManaged(true)
            setConnection(value)
          }
        } catch (error) {
          if (token === generation.current) setError(String(error.message || error))
        } finally {
          // The identity event invalidates any in-flight `perform` operation.
          // Its finally block intentionally cannot clear busy after the token
          // changes, so this refresh must release the UI itself.
          if (token === generation.current) setBusy(false)
        }
      })()
    })
  }, [cloudOrigin])

  function chooseItem(value, sourceContext = context) {
    returnPosition.current = null
    setScenarioBaseline(null)
    setProposalText(''); proposalRequest.current = null
    setDecisionIntent([])
    setItem(value); setEvaluation(null); setReport(null); setFacts('{}'); setBasis(''); setKind('MANUAL_SOURCE_OBSERVATIONS')
    const latest = sourceContext.records.filter(r => sameSubject(r.subject, value.subject))
      .sort((a, b) => b.recorded_at.localeCompare(a.recorded_at))[0] || null
    setRecord(latest); setNote(latest?.user_note || ''); setDisposition(latest?.action || 'LEAVE_UNRESOLVED'); setRequestedMaterial(latest?.requested_material || '')
    if (latest?.dev_preview_snapshot) {
      setEvaluation({ preview: latest.dev_preview_snapshot, native_execution: null })
      setFacts(json(latest.dev_preview_snapshot.observed_facts.facts)); setBasis(latest.dev_preview_snapshot.observation_note); setKind(latest.dev_preview_snapshot.observation_kind)
    }
  }
  async function refresh() {
    await perform(async live => {
      const value = await api('/context')
      if (live()) { setData(value); setItem(null); setRecord(null); setReport(null); setPriorReports(null); setReportSource(null); setEvaluation(null); setScenarioBaseline(null); setDecisionIntent([]); setNote('') }
    })
  }
  const action = (label, onClick, disabled = false, variant = 'default') => h(Button, {
    type: 'button', onClick, disabled: busy || disabled, variant,
    style: { justifySelf: 'start', minWidth: 0, maxWidth: '100%', whiteSpace: 'normal', overflowWrap: 'anywhere' }
  }, label)
  async function saveOccurrenceReview(live, reviewAction) {
    const heads = context.record_head_pins ?? []
    const previous = context.records.find(row => sameSubject(row.subject, item.subject) &&
      heads.some(head => head.artifact_ref === row.record_ref && head.artifact_hash === row.record_hash))
    const expected = previous ? pin('tender_review_record', previous, 'record') : null
    const values = {
      action: reviewAction, userNote: note, expectedHeadPin: expected,
      proposedReplacement: reviewAction === 'PROPOSE_CHANGE' ? proposalText.trim() : '',
      requestedMaterial: reviewAction === 'REQUEST_MATERIAL' ? requestedMaterial.trim() : '',
    }
    const key = JSON.stringify([context.material_context_revision, item.subject, values])
    if (proposalRequest.current?.key !== key) proposalRequest.current = { key, id: crypto.randomUUID() }
    const body = buildTenderReviewRecordCommand(context, item.subject, {
      ...values, requestId: proposalRequest.current.id,
    })
    const path = reviewAction === 'PROPOSE_CHANGE' ? '/propose-documentary-change' : '/save-review-record'
    const value = await api(path, { method: 'POST', body })
    if (!live()) return
    setData(current => ({ ...current, context: { ...current.context,
      records: [...current.context.records.filter(row => row.record_ref !== value.record_ref), value],
      record_head_pins: [...heads.filter(head => head.artifact_ref !== expected?.artifact_ref),
        pin('tender_review_record', value, 'record')],
    } }))
    setRecord(value); setReport(null); setProposalText(''); setStatus(['reviewSaved'])
    proposalRequest.current = null
  }
  const allItems = context?.source_items || []
  const scopedClauseSources = (context?.scoped_reviews ?? []).filter(review =>
    review.status === 'SOURCE_CONTEXT_READY' &&
    review.preparation_pin.artifact_hash === context?.preparation_pin?.artifact_hash &&
    review.preparation_pin.artifact_ref === context.preparation_pin.artifact_ref)
  const items = allItems.filter(i => !search || i.exact_quote.includes(search)).slice(0, 60)
  const canCompareScenarios = !managed || data?.scenario_comparison === true
  const activeScenarioHistory = scenarioHistory?.session === session ? scenarioHistory : null
  async function openManagedReviewSession(selected, live) {
    const selectedScope = connection?.scope
    const stillOwnsSession = async () => {
      const { scope, sessions } = await api('/managed-session')
      return scope?.user_id === selectedScope?.user_id
        && scope?.organization_id === selectedScope?.organization_id
        && scope?.workspace_id === selectedScope?.workspace_id
        && sessions.some(row => row.key === selected)
    }
    if (!selectedScope || !await stillOwnsSession() || !live()) return false
    await host.openSession(selected, { intent: 'main', awaitHydration: true })
    return await stillOwnsSession() && host.state.connectionId.get() === connectionId
      && host.state.profile.get() === profile && host.state.focusedStoredSessionId.get() === selected
  }
  const startClauseConversation = () => perform(async live => {
    const key = JSON.stringify([session, context.material_context_revision, item.subject])
    if (clauseRequest.current?.key !== key) clauseRequest.current = { key, id: crypto.randomUUID() }
    const value = await api('/start-clause-conversation', { method: 'POST', body: {
      subject: item.subject, material_context_revision: context.material_context_revision,
      request_id: clauseRequest.current.id
    } })
    if (!live()) return
    if (await openManagedReviewSession(value.session_ref, live)) {
      clauseRequest.current = null
    } else if (live()) {
      setStatus(['scenarioChatUnavailable'])
    }
  })
  const openContribution = selected => perform(async live => {
    if (!await openManagedReviewSession(selected, live) && live()) setStatus(['scenarioChatUnavailable'])
  })
  const handoffToChat = (text, addedStatus) => perform(async live => {
    const saved = managed && item && connection?.scope && addedStatus === 'questionForChat' ? {
      origin: cloudOrigin, scope: connection.scope, session, sessionRef: context.session_ref,
      materialRevision: context.material_context_revision, sourceHash: context.source_hash,
      subject: item.subject, search, question,
      evidenceTop: evidencePane.current.getBoundingClientRect().top - page.current.getBoundingClientRect().top
    } : null
    if (saved) pendingReviewReturn = saved
    if (managed && !await openManagedReviewSession(session, live)) {
      if (saved && pendingReviewReturn === saved) pendingReviewReturn = null
      if (live()) setStatus(['scenarioChatUnavailable'])
      return
    }
    const inserted = await host.composer.insertText(session, text, { mode: 'block' })
    if (live()) setStatus([inserted ? addedStatus : 'scenarioChatUnavailable'])
  })
  const sendFocusedQuestion = () => {
    const text = question?.text?.trim()
    if (!text || !questionKey || !item?.native_scope) return
    const key = JSON.stringify([questionKey, text])
    if (focusedQuestionSend.current.has(key)) return
    focusedQuestionSend.current.add(key)
    let claimed = false

    return perform(async live => {
      if (!live()) return
      const { decisionContext } = await api('/admit-clause-context', { method: 'POST', body: {
        subject: item.subject, material_context_revision: context.material_context_revision,
      } })
      if (!live()) return
      if (decisionContext?.sessionId !== session || !await openManagedReviewSession(session, live)) {
        if (live()) setStatus(['focusedQuestionUnavailable'])
        return
      }

      // Opening the main session can unmount this review. Composer owns the destination claim.
      claimed = host.composer.submit(session, text, { decisionContext })
      if (live()) {
        if (claimed) updateQuestion({ submittedText: text })
        setStatus([claimed ? 'focusedQuestionHandedOff' : 'focusedQuestionUnavailable'])
      }
    }).finally(() => {
      if (!claimed) focusedQuestionSend.current.delete(key)
    })
  }
  const addScenarioToChat = reference => handoffToChat(json(reference), 'scenarioInChat')
  const continuation = selectTenderContinuation(context, item)
  const sendReviewFollowup = () => {
    const text = question?.text?.trim()
    if (!text || !continuation) return
    const key = JSON.stringify([session, continuation.continuation_basis_pin.artifact_ref])
    if (focusedQuestionSend.current.has(key)) return
    focusedQuestionSend.current.add(key)
    let claimed = false

    return perform(async live => {
      if (!live()) return
      const refreshed = (await api('/context')).context
      const matches = refreshed?.source_items?.filter(source => sameSubject(source.subject, item.subject))
      const selection = matches?.length === 1 ? selectTenderContinuation(refreshed, matches[0]) : null
      if (!live()) return
      if (refreshed?.session_ref !== context.session_ref || !selection
          || json(selection) !== json(continuation) || !await openManagedReviewSession(session, live)) {
        if (live()) setStatus(['reviewFollowupUnavailable'])
        return
      }

      claimed = host.composer.submit(session, text, { decisionContext: { sessionId: session, selection } })
      if (live()) {
        if (claimed) updateQuestion({ submittedText: text })
        setStatus([claimed ? 'focusedQuestionHandedOff' : 'reviewFollowupUnavailable'])
      }
    }).finally(() => {
      if (!claimed) focusedQuestionSend.current.delete(key)
    })
  }
  const updateQuestion = update => setQuestions(current => ({
    ...current, [questionKey]: { ...current[questionKey], ...update },
  }))
  const priorProposalScope = JSON.stringify([context?.session_ref, context?.material_context_revision])
  const priorProposalItems = priorProposals?.scope === priorProposalScope ? priorProposals.items : null
  const priorReportItems = priorReports?.scope === priorProposalScope ? priorReports.items : null
  const loadPriorReports = () => perform(async live => {
    const { items } = await api('/prior-reports')
    if (live()) setPriorReports({ scope: priorProposalScope, items })
  })
  const openCitedOriginal = () => {
    if (!hasCitedOccurrence) return
    const reveal = () => inspection.open(citedTarget.subject.evidence_ref, () => {}, () => sourcePane.current)
    if (citedSourceMatches) return reveal()
    return perform(async live => {
      const source = await api('/report-source', { method: 'POST', body: pin('tender_review_report', report, 'report') })
      if (live()) {
        setReportSource(source)
        reveal()
      }
    })
  }
  const loadPriorProposals = () => perform(async live => {
    const { items } = await api('/prior-proposals')
    if (live()) setPriorProposals({ scope: priorProposalScope, items })
  })
  const resumePriorProposal = selected => perform(async live => {
    const predecessor = await api('/reopen', { method: 'POST', body: selected.predecessor_report_pin })
    if (!live()) return
    const proposal = predecessor.records.find(row =>
      row.record_ref === selected.proposal_record_pin.artifact_ref &&
      row.record_hash === selected.proposal_record_pin.artifact_hash)
    if (predecessor.session_ref !== context.session_ref || predecessor.source_hash !== selected.source_hash ||
        predecessor.source_hash === context.source_hash || predecessor.admitted_advisory || predecessor.episode_pin ||
        proposal?.action !== 'PROPOSE_CHANGE' || proposal.status !== 'RECORDED' || !proposal.proposed_replacement.trim()) {
      throw Error(t('priorProposalChanged'))
    }
    setRevisionBasis({
      session, sourceHash: predecessor.source_hash, quote: proposal.exact_quote,
      link: {
        schema_version: 'tender_document_revision_link.v1',
        predecessor_report_pin: pin('tender_review_report', predecessor, 'report'),
        proposal_record_pin: pin('tender_review_record', proposal, 'record')
      }
    })
    setReport(predecessor)
    setPriorProposals(null)
  })
  const hasRevisionBasis = revisionBasis?.session === session
  const isRevision = hasRevisionBasis && revisionBasis.sourceHash !== context?.source_hash
  const currentRevisionReview = Boolean(item && record?.status === 'RECORDED'
    && record.target_artifact_pin?.artifact_kind === context?.target_artifact_pin?.artifact_kind
    && record.target_artifact_pin?.artifact_ref === context?.target_artifact_pin?.artifact_ref
    && record.target_artifact_pin?.artifact_hash === context?.target_artifact_pin?.artifact_hash
    && record.preparation_pin?.artifact_kind === context?.preparation_pin?.artifact_kind
    && record.preparation_pin?.artifact_ref === context?.preparation_pin?.artifact_ref
    && record.preparation_pin?.artifact_hash === context?.preparation_pin?.artifact_hash
    && sameSubject(record.subject, item.subject))
  async function runAdvisory(live) {
    if (!selectedRelease || !item) throw Error(t('selectSourceAndPack'))
    const pack = verifiedPackage ?? (await api('/download-published-pack', {
      method: 'POST', body: { release_pin: selectedRelease.pin },
    })).package
    if (pack.release_pin.artifact_hash !== selectedRelease.pin.artifact_hash) throw Error(t('releaseMismatch'))
    if (!live()) return
    setPublishedPack(pack)
    const value = await api('/execute-published-pack', { method: 'POST', body: {
      package: pack, release_pin: selectedRelease.pin, target_evidence_ref: item.subject.evidence_ref,
      ...(isRevision ? { document_revision: revisionBasis.link } : {}),
    } })
    if (live()) {
      setNativeExecution(value.native_execution ?? null)
      setReport(value.report)
      if (value.execution_locus === 'hosted') {
        const unknown = value.report.admitted_advisory.rule_evaluations.filter(row => row.outcome === 'UNKNOWN').length
        setStatus(['hostedExecution', unknown])
      } else {
        setStatus(['executionParity', value.native_execution.parity,
          value.native_execution.rule_outcomes.filter(row => row.outcome === 'UNKNOWN').length])
      }
    }
  }
  async function saveManualRevisionReport(live) {
    if (!isRevision || !item || reviewRole !== 'reviewer' || !currentRevisionReview || !noEligibleLawPack) {
      throw Error(t('noEligibleLawPack'))
    }
    const value = await api('/save-revision-report', { method: 'POST', body: {
      document_revision: revisionBasis.link,
      legal_verification_status: 'UNAVAILABLE_NO_ELIGIBLE_LAW_PACK',
      record_pin: pin('tender_review_record', record, 'record'),
    } })
    if (live()) {
      setReport(value)
      setNativeExecution(null)
      setStatus(['reportSaved'])
    }
  }
  const reportContributions = managed && report
    ? (context?.document_decision_contributions?.[report.report_ref] || []).flatMap(link => {
      const parent = connection?.sessions.find(row => row.key === link.session_key)
      return parent ? [{ key: parent.key, title: parent.title, basis: link.basis }] : []
    }) : []
  const checkedContributions = selectedContributions && selectedContributions.report === report?.report_ref
    ? selectedContributions.keys : []
  const firstParents = firstReviewParents?.session === session ? firstReviewParents.parents : []
  const parentSessions = (connection?.sessions || []).filter(row => row.key !== session)
  const setFirstParent = (index, value) => {
    const next = firstParents.slice()
    next[index] = value
    setFirstReviewParents({ session, parents: next })
  }
  const loadClauseResults = (index, key) => perform(async live => {
    const value = await api('/clause-decision-bases', { method: 'POST', body: { session_key: key } })
    if (live()) setFirstParent(index, { key, bases: value.bases, selected: '' })
  })
  const reviewClauseConversation = index => perform(async live => {
    const parent = firstParents[index]
    const documentScope = { start: Number(documentRange.start), end: Number(documentRange.end) }
    const body = { session_key: parent.key, material_context_revision: context.material_context_revision,
      document_scope: documentScope, review_start: Number(parent.start), review_end: Number(parent.end),
      message: parent.question.trim() }
    const key = JSON.stringify(body)
    if (clauseReviewRequests.current[index]?.key !== key) {
      clauseReviewRequests.current[index] = { key, id: crypto.randomUUID() }
    }
    const result = await api('/review-clause-conversation', { method: 'POST', timeoutMs: 180000,
      body: { ...body, request_id: clauseReviewRequests.current[index].id } })
    if (!live()) return
    const refreshed = await api('/clause-decision-bases', { method: 'POST', body: { session_key: parent.key } })
    if (live()) setFirstParent(index, { ...parent, bases: refreshed.bases,
      selected: refreshed.bases.some(entry => entry.basis.artifact_ref === result.basis.artifact_ref)
        ? result.basis.artifact_ref : '', answer: result.message })
  })
  const paragraphNumber = (label, value, onChange) => field(t(label), h(Input, {
    'aria-label': t(label), type: 'number', min: 1, step: 1, value: value || '', disabled: busy,
    onChange: event => onChange(event.target.value)
  }))
  const combineClauseConversations = () => perform(async live => {
    const linked = report ? {
      report: pin('tender_review_report', report, 'report'),
      parent_bases: reportContributions.filter(parent => checkedContributions.includes(parent.key)).map(parent => parent.basis)
    } : {
      session_keys: firstParents.map(parent => parent.key),
      parent_bases: firstParents.map(parent => parent.bases.find(entry => entry.basis.artifact_ref === parent.selected).basis)
    }
    const body = { ...linked, material_context_revision: context.material_context_revision, message: combinedQuestion.trim() }
    const key = JSON.stringify(body)
    if (combineRequest.current?.key !== key) combineRequest.current = { key, id: crypto.randomUUID() }
    const value = await api('/combine-clause-conversations', { method: 'POST', timeoutMs: 180000,
      body: { ...body, request_id: combineRequest.current.id } })
    if (live()) setCombinedAnswer({ session, report: report?.report_ref, value, saveId: crypto.randomUUID() })
  })
  const saveCombinedClauseReview = () => perform(async live => {
    const value = await api('/save-combined-clause-review', { method: 'POST', body: {
      request_id: combinedAnswer.saveId, material_context_revision: context.material_context_revision,
      predecessor: report ? pin('tender_review_report', report, 'report') : null,
      continuation_basis: combinedAnswer.value.continuation_basis, formation: combinedAnswer.value.formation
    } })
    if (live()) {
      setReport(value); setCombinedAnswer(null); setStatus(['reportSaved'])
    }
  })
  const previews = managed ? (activeScenarioHistory?.previews || []) : (data?.previews || [])
  const savedScenario = scenarioBaseline && sameSubject(scenarioBaseline.subject, item?.subject)
    ? scenarioBaseline
    : previews.find(saved => saved.weighted_scenario && sameSubject(saved.subject, item?.subject))
  const reopenScenario = saved => perform(async live => {
    const reopened = await api('/reopen', { method: 'POST', body: pin('tender_dev_preview', saved, 'preview') })
    if (!live()) return
    setItem(allItems.find(source => sameSubject(source.subject, reopened.subject)) || null)
    setModelRef(reopened.model_binding.model_pin.artifact_ref)
    setFacts(json(reopened.observed_facts.facts))
    setBasis(reopened.observation_note)
    setKind(reopened.observation_kind)
    setScenarioRule(reopened.weighted_scenario.selection.rule_id)
    setSecondWeight(reopened.weighted_scenario.selection.second_fact_ref)
    setDecisionIntent(reopened.decision_intent ?? [])
    setScenarioBaseline(reopened)
    setEvaluation({ preview: reopened, native_execution: null })
    setReport(null)
    setRecord(null)
    setStatus(['scenarioReopened'])
  })
  const preview = evaluation?.preview
  const weightedRules = (model?.rules || []).filter(rule => rule.source_modality === 'obligation'
    && rule.disposition_effects?.length === 1 && rule.disposition_effects[0].operator === 'GE'
    && model.fact_definitions.some(fact => fact.fact_ref === rule.disposition_effects[0].fact_ref && fact.weight_axis?.role === 'price' && fact.weight_axis.unit === 'basis_points'))
  const selectedWeightRule = weightedRules.find(rule => rule.rule_id === scenarioRule)
  const priceWeight = selectedWeightRule?.disposition_effects[0].fact_ref
  const allocation = model?.fact_definitions.find(fact => fact.fact_ref === priceWeight)?.weight_axis?.allocation_ref
  const secondAxes = (model?.fact_definitions || []).filter(fact => fact.weight_axis?.role === 'nonprice'
    && fact.weight_axis.unit === 'basis_points' && fact.weight_axis.allocation_ref === allocation)
  const scenarioSelection = kind === 'COUNTERFACTUAL' && priceWeight && secondAxes.some(fact => fact.fact_ref === secondWeight)
    ? { rule_id: scenarioRule, price_fact_ref: priceWeight, second_fact_ref: secondWeight } : null
  const sourceGroundedReport = report?.coverage === 'SOURCE_GROUNDED_ADVICE_RECORDED_NATIVE_INSPECTION_NOT_RUN'
  const savedReports = (context?.reports || []).filter(r => r.schema_version === 'tender_review_report.v1' && (r.records?.some(record => record.dev_preview_snapshot) || r.admitted_advisory))
  useEffect(() => {
    if (!data || (view !== 'documents' && view !== 'law-packs')) return
    const targetId = view === 'documents' ? 'knowledge-documents' : 'knowledge-law-packs'
    requestAnimationFrame(() => document.getElementById(targetId)?.scrollIntoView({ block: 'start' }))
  }, [data, view])
  useEffect(() => {
    if ((!managed && !connection) || data || view !== 'law-packs') return
    let current = true
    setAdmittedReadback(null)
    api('/admitted-law-packs')
      .then(value => { if (current) setAdmittedReadback(value) })
      .catch(() => { if (current) setAdmittedReadback({}) })
    api('/default-law-pack')
      .then(pack => { if (current) setIncludedReadback(pack) })
      .catch(() => { if (current) setIncludedReadback({ status: 'UNAVAILABLE' }) })
    return () => { current = false }
  }, [managed, connection, data, view, api])
  useEffect(() => {
    if (!managed || !data?.scenario_comparison || view !== 'review' || data.session_ref !== session) return
    let current = true
    setScenarioHistory(null)
    api('/scenario-history')
      .then(previews => { if (current) setScenarioHistory({ session, previews }) })
      .catch(() => { if (current) setScenarioHistory({ session, failed: true }) })
    return () => { current = false }
  }, [data, managed, api, session, view])
  useEffect(() => {
    if (!data || view !== 'overview') return
    let current = true
    api('/catalog-coverage')
      .then(value => { if (current) setCatalogReadback(value) })
      .catch(() => { if (current) setCatalogReadback(null) })
    return () => { current = false }
  }, [data, managed, view, api])
  const catalogTime = (label, iso) => h('p', null, t(label), ' ',
    iso ? h('time', { dateTime: iso }, iso) : t('unknownCoverage'))
  const catalogLink = (url, label) => url?.startsWith('https://')
    ? h('a', { href: url, target: '_blank', rel: 'noreferrer' }, label) : label
  const catalogCoverage = catalogReadback?.catalogs.length
    ? catalogReadback.catalogs.map(row => h('section', { key: row.source_mode + ':' + row.catalog_key },
      h('p', null, catalogLink(row.listing_url, row.publisher)),
      h('p', null, row.scope),
      row.source_mode === 'HISTORICAL_REPLAY' && h('p', null, t('catalogReplay')),
      h('p', null, t(row.coverage === 'COMPLETE' ? 'catalogComplete' : 'catalogIncomplete')),
      catalogTime('catalogAttempt', row.attempted_at),
      catalogTime(row.source_mode === 'HISTORICAL_REPLAY' ? 'catalogLastReplay' : 'catalogLastComplete', row.last_complete_at),
      row.latest_complete_original && h('p', null,
        catalogLink(row.latest_complete_original.url, t('catalogOriginal')), ' ',
        h('code', null, row.latest_complete_original.content_hash)),
      h('code', null, row.observation_pin.artifact_hash)))
    : t('unknownCoverage')
  const knowledgeNavigation = h('nav', { 'aria-label': t('knowledge'), style: { display: 'flex', flexWrap: 'wrap', gap: 8 } },
    ...[
      ['overview', t('assets')],
      ['documents', t('documents')],
      ['law-packs', t('packs')]
    ].map(([section, label]) => h(Button, {
      key: section, type: 'button', variant: 'ghost',
      'aria-current': view === section ? 'page' : undefined,
      style: { minWidth: 0, maxWidth: '100%', whiteSpace: 'normal', overflowWrap: 'anywhere' },
      onClick: () => setView(section)
    }, label)))
  const overview = context && h('section', { style: stack, 'data-testid': 'native-knowledge-overview' },
    h('dl', { style: { display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(min(100%, 140px), 1fr))', columnGap: 16, rowGap: 8, margin: 0 } },
      h('dt', null, t('documents')),
      h('dd', { style: { ...mono, margin: 0 } }, `${t('passageCount', context.source_items?.length ?? 0)} · ${context.target_artifact_pin?.artifact_ref ?? t('noDocumentSelected')}`),
      h('dt', null, t('packs')),
      h('dd', { style: { margin: 0 } }, context.admitted_advisory_releases?.length
        ? context.admitted_advisory_releases.map(release => `${release.jurisdiction} · ${release.rule_sections.join(', ')} · ${release.pin.artifact_ref} · ${release.pin.artifact_hash}`).join('; ')
        : t('noPack')),
      h('dt', null, t('coverage')),
      h('dd', { style: { margin: 0 } }, catalogCoverage),
      h('dt', null, t('reports')),
      h('dd', { style: { margin: 0 } }, String(savedReports.length))),
    catalogReadback?.revision_work.length > 0 && h('details', null,
      h('summary', null, t('catalogRevisions')),
      h('ul', null, ...catalogReadback.revision_work.map(row =>
        h('li', { key: row.work_id }, h('code', null, row.work_id), ' · ',
          h('code', null, row.observation_pin.artifact_hash))))),
    h(Button, { type: 'button', variant: 'secondary', onClick: () => setView('review') }, t('review')))

  return h('main', { ref: page, 'data-testid': 'native-tender-page', style: { ...stack, padding: 'clamp(8px, 4%, 24px)', height: '100%', overflow: 'auto', overflowWrap: 'anywhere', alignContent: 'start' } },
    h('header', { style: stack },
      h('h1', { style: { margin: 0, fontSize: 22, fontWeight: 600 } }, view === 'overview' ? t('assets') : view === 'documents' ? t('documents') : view === 'law-packs' ? t('packs') : t('tenderLawReview')),
      knowledgeNavigation,
      h('strong', { role: 'note' }, t('advisoryNotALegalFinding')),
      h('p', { style: { margin: 0 } }, t('runTheExactPublishedAdmittedKnowledge'))),
    error && h('div', { role: 'alert', style: { whiteSpace: 'pre-wrap' } }, error),
    status && h('div', { role: 'status' }, t(...status)),
    busy && h('div', { role: 'status' }, t('working')),
    !data && view === 'law-packs' && includedPack && h('section', { style: stack, 'data-testid': 'native-tender-included-pack' },
      h('h2', { style: { margin: 0, fontSize: 16 } }, t('publishedTenderLawKnowledgePack')),
      h('p', { role: 'status' }, includedPack.status === 'AVAILABLE'
        ? t('includedLawPack', includedPack.version) : t('includedLawPackUnavailable')),
      includedPack.status === 'AVAILABLE' && h('code', { style: mono }, includedPack.release_pin.artifact_hash)),
    !data && view === 'law-packs' && (managed || connection) &&
      h('section', { style: stack, 'data-testid': 'native-tender-admitted-packs' },
        h('h2', { style: { margin: 0, fontSize: 16 } }, t('admittedPacks')),
        additionalPacks?.length > 0 ? h('ul', null, additionalPacks.map(({ pin, jurisdiction, rule_sections }) =>
          h('li', { key: pin.artifact_hash }, jurisdiction + ' · ' + rule_sections.join(', '),
            h('div', null, h('code', null, pin.artifact_hash))))) :
          h('p', { role: 'status' }, t(!admittedReadback ? 'loadingAdmittedPacks' :
            additionalPacks ? 'noAdmittedPacks' : 'admittedPacksUnavailable'))),
    !data && h('section', { style: { ...stack, maxWidth: 520 } },
      h('h2', { style: { margin: 0, fontSize: 16 } }, managed ? t('workspaceReviewSessions') : t('managedSignIn')),
      !managed && window.hermesDesktop && h('div', { style: stack },
        h('p', null, 'Use the Semantier Cloud account already signed in from Core Chat.'),
        action('Sign in to Semantier Cloud', () => perform(async live => {
          if (!cloudOrigin) throw new Error('Add Semantier Cloud from Core Chat first.')
          const identity = await window.hermesDesktop.workspace.login(cloudOrigin)
          if (!identity.authenticated) throw new Error('Semantier Cloud sign-in did not complete.')
          const value = await api('/managed-session')
          if (live()) { setManaged(true); setConnection(value); setStatus(['signedInSelectTheRetainedTender']) }
        }))),
      connection && select(t('tenderReviewSession'), session, connection.sessions.map(s => [s.key, s.title]), setSession, busy),
      connection && action(t('openReviewSession'), () => perform(async live => {
        const value = await api('/context')
        if (live()) { setData(value); setStatus(['retainedDocumentAndExactModelCatalog']) }
      }), !session)),
    data && h('section', { style: stack },
      h('div', { style: { display: 'flex', gap: 12, flexWrap: 'wrap', alignItems: 'center' } },
        h('span', null, t('organization') + data.scope.organization_id),
        h('span', { style: mono }, t('workspace') + data.scope.workspace_id),
        h('span', null, t('nativeProfile') + profile),
        action(t('reloadSavedReview'), refresh),
        managed && action(t('changeReviewSession'), () => {
          const inventory = connection
          clearReview()
          setConnection(inventory)
        })
      ),
      view === 'overview' && overview,
      view === 'review' && context && h('details', { style: stack, key: context.session_ref },
        h('summary', null, t('decisionDesign')),
        h(DecisionIntentEvidence, {
          key: JSON.stringify([context.session_ref, context.material_context_revision]),
          materials: context.reference_materials,
          candidates: context.decision_intent_candidates,
          entries: decisionIntent,
          updateEntries: !managed && scenarioSelection && !busy ? entries => { setDecisionIntent(entries); setEvaluation(null) } : undefined,
        }),
        !canCompareScenarios ? h('p', null, t('developmentScenariosOnly')) : h(ScenarioComparison, {
          key: 'comparison:' + JSON.stringify([context.session_ref, context.material_context_revision]),
          scenarios: previews,
          request: api,
          addScenarioToChat: session && !busy ? addScenarioToChat : undefined,
        })),
      !managed && field(t('openOriginalDocxWithNativeFile'), h('input', { type: 'file', accept: '.docx',
        'aria-label': t('openOriginalDocx'), disabled: busy,
        onChange: event => {
          const file = event.target.files?.[0]
          event.target.value = ''
          if (!file) return
          perform(async live => {
            if (file.size > 20 * 1024 * 1024) throw Error(t('docxTooLarge'))
            const bytes = new Uint8Array(await file.arrayBuffer())
            let binary = ''
            for (let offset = 0; offset < bytes.length; offset += 8192) binary += String.fromCharCode(...bytes.subarray(offset, offset + 8192))
            const value = await api('/import-docx', { method: 'POST', body: {
              filename: file.name, content_base64: btoa(binary), cursor_ref: context.cursor_ref,
              expected_material_context_revision: context.material_context_revision } })
            if (live()) { setData(value); setItem(null); setEvaluation(null); setScenarioBaseline(null); setDecisionIntent([]); setRecord(null); setReport(null); setNativeExecution(null); setProposalText(''); proposalRequest.current = null; setNote(''); setStatus(['docxImported']) }
          })
        } })),
      managed && view === 'review' && context?.status === 'READY' &&
        (!hasRevisionBasis || isRevision) && context.material_context_revision > 0 && h('section', { style: stack },
          action(t('loadPriorProposals'), loadPriorProposals, false, 'outline'),
          priorProposalItems?.length === 0 && h('p', { role: 'status' }, t('noPriorProposals')),
          ...(priorProposalItems ?? []).map(proposal => h('div', {
            key: proposal.predecessor_report_pin.artifact_ref + ':' + proposal.proposal_record_pin.artifact_ref,
          },
          h('time', { dateTime: proposal.recorded_at }, proposal.recorded_at),
          h('blockquote', { style: quoteStyle }, proposal.proposed_replacement),
          action(t('resumePriorProposal'), () => resumePriorProposal(proposal), false, 'outline')))),
      hasRevisionBasis && !isRevision && h('p', { role: 'status' }, t('importSuccessor')),
      h('section', { id: 'knowledge-law-packs', style: stack, 'data-testid': 'native-tender-published-pack' },
        h('h2', { style: { margin: 0, fontSize: 16 } }, t('publishedTenderLawKnowledgePack')),
        h('p', null, t('downloadOneExactAdmittedReleaseFrom')),
        includedPack && h('p', { role: 'status' }, includedPack.status === 'AVAILABLE'
          ? t('includedLawPack', includedPack.version) : t('includedLawPackUnavailable')),
        advisoryReleases.length > 0 && select(t('admittedLawRelease'), selectedRelease?.pin.artifact_ref ?? '',
          advisoryReleases.map(release => [release.pin.artifact_ref, release.pin.artifact_hash === includedPack?.release_pin.artifact_hash
            ? t('includedLawPack', includedPack.version) : `${release.jurisdiction} · ${release.rule_sections.join(', ')}`]),
          ref => { setPublishedReleaseRef(ref); setNativeExecution(null) }, busy),
        action(t('downloadPack'), () => perform(async live => {
          if (!selectedRelease) throw Error(t('selectAdmittedPack'))
          const value = await api('/download-published-pack', { method: 'POST', body: { release_pin: selectedRelease.pin } })
          if (live()) {
            setPublishedPack(value.package)
            setNativeExecution(null)
            setStatus([value.execution_locus === 'hosted' ? 'hostedPackDownloaded' : 'packDownloaded'])
          }
        }), !selectedRelease),
        verifiedPackage && h('div', { style: mono }, t('packIdentity', verifiedPackage.package_hash, verifiedPackage.release_pin.artifact_hash)),
        action(t(isRevision ? 'recheckRevision' : 'runPublishedPackAndSaveAdvisory'),
          () => perform(runAdvisory), !selectedRelease || !item || (!includedSelected && !verifiedPackage)
            || (isRevision && (reviewRole !== 'reviewer' || !currentRevisionReview))),
        noEligibleLawPack && isRevision && h('p', { role: 'status' }, t('noEligibleLawPack')),
        noEligibleLawPack && isRevision && reviewRole === 'reviewer' && action(
          t('saveManualRevisionReport'),
          () => perform(saveManualRevisionReport),
          !currentRevisionReview,
        ),
        nativeExecution && h('details', { open: true }, h('summary', null, t('nativeExecutionReceipt')),
          h('pre', { style: { ...mono, whiteSpace: 'pre-wrap' } }, json(nativeExecution)))),
      h('div', { style: mono }, t('document') + json(context.target_artifact_pin)),
      managed && data.document_clause_start && !report && parentSessions.length > 1 &&
        h('section', { style: stack },
          h('h3', null, t('documentDecisionContributions')),
          paragraphNumber('reviewDocumentStart', documentRange.start, start => setDocumentRange({ ...documentRange, start })),
          paragraphNumber('reviewDocumentEnd', documentRange.end, end => setDocumentRange({ ...documentRange, end })),
          ...[0, 1].map(index => {
            const parent = firstParents[index]
            const other = firstParents[1 - index]?.key
            return h('div', { key: index, style: stack },
              select(t('clauseConversation'), parent?.key || '',
                parentSessions.filter(row => row.key !== other).map(row => [row.key, row.title]),
                key => loadClauseResults(index, key), busy),
              parent && h('div', { style: stack },
                paragraphNumber('reviewClauseStart', parent.start, start => setFirstParent(index, { ...parent, start })),
                paragraphNumber('reviewClauseEnd', parent.end, end => setFirstParent(index, { ...parent, end })),
                field(t('clauseQuestion'), h(Textarea, { 'aria-label': t('clauseQuestion'), maxLength: 2000,
                  value: parent.question || '', disabled: busy,
                  onChange: event => setFirstParent(index, { ...parent, question: event.target.value }) })),
                action(t('reviewClause'), () => reviewClauseConversation(index),
                  !documentRange.start || !documentRange.end || !parent.start || !parent.end || !parent.question?.trim()),
                parent.answer && h('p', { style: { ...quoteStyle, whiteSpace: 'pre-wrap' } }, parent.answer)),
              parent && (parent.bases.length
                ? select(t('clauseResult'), parent.selected,
                  parent.bases.map(entry => [entry.basis.artifact_ref, String(entry.message_id)]),
                  selected => setFirstParent(index, { ...parent, selected }), busy)
                : h('p', { role: 'status' }, t('noClauseResult'))))
          }),
          field(t('combinedReviewQuestion'), h(Textarea, { 'aria-label': t('combinedReviewQuestion'),
            maxLength: 2000, value: combinedQuestion, disabled: busy,
            onChange: event => setCombinedQuestion(event.target.value) })),
          action(t('combineClauseConversations'), combineClauseConversations,
            !firstParents[0]?.selected || !firstParents[1]?.selected || !combinedQuestion.trim()),
          combinedAnswer?.session === session && !combinedAnswer.report &&
            h('section', null, h('h3', null, t('proposedDocumentDecision')),
              h('p', { style: { ...quoteStyle, whiteSpace: 'pre-wrap' } }, combinedAnswer.value.message),
              action(t('saveCombinedClauseReview'), saveCombinedClauseReview))),
      savedReports.length > 0 && h('details', null,
        h('summary', null, t('savedDevelopmentReviewReports')),
        ...savedReports.map(saved => action(t('openSavedReport') + saved.recorded_at, () => perform(async live => {
          const value = await api('/reopen', { method: 'POST', body: pin('tender_review_report', saved, 'report') })
          if (live()) {
            setReport(value)
            const reviewed = value.records.find(r => r.dev_preview_snapshot) || null
            setRecord(reviewed); setNote(reviewed?.user_note || '')
            setItem(reviewed ? context.source_items.find(i => sameSubject(i.subject, reviewed.subject)) || null : null)
            setModelRef(reviewed?.dev_preview_snapshot?.model_binding.model_pin.artifact_ref || '')
            setFacts(json(reviewed?.dev_preview_snapshot?.observed_facts.facts || {})); setBasis(reviewed?.dev_preview_snapshot?.observation_note || ''); setKind(reviewed?.dev_preview_snapshot?.observation_kind || 'MANUAL_SOURCE_OBSERVATIONS')
            setDisposition(reviewed?.action || 'LEAVE_UNRESOLVED'); setRequestedMaterial(reviewed?.requested_material || '')
            setEvaluation(reviewed ? { preview: reviewed.dev_preview_snapshot, native_execution: null } : null)
            setStatus(['reportReopened'])
          }
        })))),
      h('div', { style: { display: 'grid', gridTemplateColumns: 'repeat(auto-fit,minmax(min(100%,300px),1fr))', gap: 24, alignItems: 'start' } },
        h('section', { id: 'knowledge-documents', ref: sourcePane, tabIndex: -1, style: stack,
          onKeyDown: e => {
            if (e.key === 'Escape' && !e.defaultPrevented && citedSourceMatches) {
              e.stopPropagation()
              returnToReport()
            }
          } },
          h('h2', { style: { margin: 0, fontSize: 16 } }, t('documentSource')),
          view === 'review' && select(t('reviewRole'), reviewRole,
            [['author', t('selfReview')], ['reviewer', t('professionalReview')]],
            role => {
              setReviewRole(role)
              setProposalText('')
              proposalRequest.current = null
            }, busy),
          managed && session && displayedSource?.source_identity_ref && (!reportAdvisory || citedSourceMatches) &&
            h(TenderDocumentCanvas, {
              context: displayedSource, item: reportAdvisory ? (citedSourceMatches ? citedTarget : null) : item,
              session, request: api,
              onEvidenceReady: restorePageScroll,
              scopeKey: [connectionId, gateway, profile], t,
            }),
          citedSourceMatches && action(t('returnToCitingReport'), returnToReport, false, 'outline'),
          scopedClauseSources.length > 0 && h('section', { style: stack, 'data-testid': 'tender-scoped-clause-sources' },
            h('h3', null, t('scopedClauseSources')),
            ...scopedClauseSources.map(review => h('div', { key: review.review_ref, style: stack },
              ...review.positions.filter(position => position.occurrence).map(({ position, occurrence }) =>
                h('details', { key: position },
                  h('summary', null, t('sourceParagraph', position)),
                  h('blockquote', { style: quoteStyle }, occurrence.exact_quote),
                  h('details', null, h('summary', null, t('documentOccurrenceAndExactAnchor')),
                    h('pre', { style: { ...mono, whiteSpace: 'pre-wrap' } },
                      json({ evidence: occurrence.evidence, location: occurrence.location })))))))),
          field(t('findAClause'), h(Input, { 'aria-label': t('findTenderClause'), value: search, disabled: busy, onChange: e => setSearch(e.target.value) })),
          h('div', { 'data-testid': 'native-tender-sources', style: { ...stack, maxHeight: 240, overflow: 'auto', gap: 4 } },
            ...items.map(i => h(Button, { key: i.subject.evidence_ref, type: 'button', variant: 'ghost', disabled: busy,
              style: { textAlign: 'left', whiteSpace: 'normal', overflowWrap: 'anywhere', minWidth: 0, justifyContent: 'flex-start' },
              onClick: () => chooseItem(i), 'aria-pressed': sameSubject(item?.subject, i.subject) }, i.exact_quote))),
          h('small', null, t('showingUpToMatchingSourceOccurrences')),
          item && h('section', { ref: evidencePane, style: stack, 'data-testid': 'native-tender-document-evidence' },
            h('h3', { style: { margin: 0 } }, t('selectedOriginalClause')),
            h('blockquote', { style: quoteStyle }, item.exact_quote),
            managed && view === 'review' && h('div', { style: stack },
              !question?.open && action(t(question?.text ? 'resumeQuestion' : 'askAboutClause'),
                () => updateQuestion({ open: true }), false, 'outline'),
              question?.open && h('div', { style: stack },
                field(t('questionForChat'), h(Textarea, {
                  autoFocus: returnPosition.current === null, value: question.text ?? '', maxLength: 2000, disabled: busy,
                  onChange: event => updateQuestion({ text: event.target.value }),
                })),
                continuation && action(t('sendReviewFollowup'), sendReviewFollowup,
                  !question.text?.trim() || question.submittedText === question.text.trim()),
                item.native_scope && action(t('sendFocusedQuestion'), sendFocusedQuestion,
                  !question.text?.trim() || question.submittedText === question.text.trim()),
                action(t('openQuestionInChat'), () => handoffToChat(
                  question.text.trim() + '\n\n' + json({
                    source_identity_ref: context.source_identity_ref,
                    source_hash: context.source_hash,
                    evidence_ref: item.subject.evidence_ref,
                    selector_hash: item.subject.selector_hash,
                  }), 'questionForChat'), !question.text?.trim()),
                action(t('deferQuestion'), () => updateQuestion({ open: false }), false, 'outline'))),
            isRevision && h('section', { style: stack },
              h('h3', null, t('compareRevision')),
              h('dl', { style: stack },
                h('dt', null, t('originalWording')), h('dd', { style: quoteStyle }, revisionBasis.quote),
                h('dt', null, t('revisedWording')), h('dd', { style: quoteStyle }, item.exact_quote))),
            managed && data.document_clause_start && item.native_scope && action(t('startClauseConversation'), startClauseConversation),
            h('details', null, h('summary', null, t('documentOccurrenceAndExactAnchor')),
              h('pre', { style: { ...mono, whiteSpace: 'pre-wrap' } }, json({ subject: item.subject, location: item.resolved_location }))))),
        view === 'review' && item?.subject.kind === 'SOURCE_OCCURRENCE' && context.preparation_pin &&
          h('section', { style: stack, 'data-testid': 'native-tender-proposal-editor' },
            h('h3', null, t(reviewRole === 'author' ? 'authorReplacement' : 'reviewerReplacement')),
            field(t('documentaryChangeText'), h(Textarea, { 'aria-label': t('documentaryChangeText'),
              maxLength: 20000, value: proposalText, disabled: busy,
              onChange: event => setProposalText(event.target.value) })),
            managed && reviewRole === 'reviewer' && h('div', { style: stack },
              field(t('advisoryNote'), h(Textarea, {
                value: note, maxLength: 20000, disabled: busy,
                onChange: event => setNote(event.target.value),
              })),
              select(t('reviewerDisposition'), disposition, [
                ['RECORD_CONCERN', t('recordConcern')],
                ['LEAVE_UNRESOLVED', t('leaveUnresolved')],
                ['REQUEST_MATERIAL', t('requestMaterial')],
              ], setDisposition, busy),
              disposition === 'REQUEST_MATERIAL' && field(t('requestedMaterial'), h(Input, {
                value: requestedMaterial, maxLength: 2000, disabled: busy,
                onChange: event => setRequestedMaterial(event.target.value),
              })),
              action(t('saveAssessment'), () => perform(live => saveOccurrenceReview(live, disposition)),
                !['RECORD_CONCERN', 'LEAVE_UNRESOLVED', 'REQUEST_MATERIAL'].includes(disposition)
                  || !note.trim() || (disposition === 'REQUEST_MATERIAL' && !requestedMaterial.trim()))),
            action(t('submitDocumentaryChange'), () => perform(live => saveOccurrenceReview(live, 'PROPOSE_CHANGE')), !proposalText.trim()),
            action(t('retainOriginal'), () => {
              setProposalText('')
              proposalRequest.current = null
            }, !proposalText.trim(), 'outline')),
        !managed && h('section', { style: stack },
          h('h2', { style: { margin: 0, fontSize: 16 } }, t('developmentModel')),
          select(t('developmentModel'), modelRef, data.models.map(m => [m.model_pin.artifact_ref, 'DEV · ' + m.model_pin.artifact_hash]), value => { setModelRef(value); setEvaluation(null) }, busy),
          model && h('div', { 'data-testid': 'native-tender-model', style: { ...stack, gap: 8 } },
            h('div', { style: mono }, model.model_pin.artifact_ref),
            h('div', { style: mono }, t('binding') + model.binding_hash),
            h('div', null, t('semantics') + model.semantic_profile),
            h('div', { style: mono }, t('sourceVersion') + model.source_version)),
          field(t('observationMode'), select(t('observationMode'), kind,
            [['MANUAL_SOURCE_OBSERVATIONS', t('observedDocumentFacts')], ['COUNTERFACTUAL', t('counterfactualNotDocumentFacts')]],
            value => { setKind(value); setEvaluation(null) }, busy)),
          field(t('developmentFacts'), h(Textarea, { 'aria-label': t('nativeDevelopmentFacts'), value: facts, disabled: busy,
            style: { minHeight: 110, ...mono }, onChange: e => { setFacts(e.target.value); setEvaluation(null) } })),
          kind === 'COUNTERFACTUAL' && weightedRules.length > 0 && h('details', { style: stack },
            h('summary', null, t('weightedEdit')),
            select(t('weightedFloorSelector'), scenarioRule, weightedRules.map(rule => [rule.rule_id, rule.rule_id]),
              value => { setScenarioRule(value); setSecondWeight(''); setEvaluation(null) }, busy),
            priceWeight && select(t('weightedSecondSelector'), secondWeight, secondAxes.map(fact => [fact.fact_ref, fact.definition]),
              value => { setSecondWeight(value); setEvaluation(null) }, busy),
            scenarioSelection && [priceWeight, secondWeight].map(ref => h('div', { key: ref },
              field(model.fact_definitions.find(fact => fact.fact_ref === ref).definition, h(Input, {
                type: 'number', step: 1, disabled: busy, placeholder: t('weightedUnit'), value: weightValue(facts, ref),
                onChange: event => {
                  try {
                    const current = JSON.parse(facts)
                    setFacts(json({ ...current, [ref]: event.target.value === '' ? null : Number(event.target.value) }))
                    setEvaluation(null)
                  } catch { setError(t('weightedInvalidFacts')) }
                },
              }))))),
          savedScenario && !preview && !busy && h('p', { role: 'status' }, t('scenarioNeedsEvaluation')),
          savedScenario && action(t('resetScenario'), () => reopenScenario(savedScenario)),
          field(t('observationBasis'), h(Textarea, { 'aria-label': t('nativeObservationBasis'), value: basis, disabled: busy, onChange: e => { setBasis(e.target.value); setEvaluation(null) } })),
          action(t('evaluateSelectedDevModel'), () => perform(async live => {
            const value = await api('/evaluate', { method: 'POST', body: {
              cursor_ref: context.cursor_ref, expected_material_context_revision: context.material_context_revision,
              target_artifact_pin: context.target_artifact_pin, preparation_pin: context.preparation_pin,
              model_pin: model.model_pin, binding_hash: model.binding_hash,
              subject: item.subject, observations: JSON.parse(facts), observation_kind: kind, observation_note: basis, weighted_scenario: scenarioSelection,
              ...(scenarioSelection && decisionIntent.length ? { decision_intent: decisionIntent } : {}) } })
            if (live()) {
              setEvaluation(value)
              if (value.preview.weighted_scenario) {
                setScenarioBaseline(value.preview)
                setData(previous => ({
                  ...previous, previews: [value.preview, ...(previous.previews || []).filter(saved => saved.preview_ref !== value.preview.preview_ref)],
                }))
              }
              setStatus(['evaluationVerified']); setReport(null)
            }
          }), !item || !model || !basis))),
      preview && h('section', { style: stack, 'data-testid': 'native-tender-result' },
        h('h2', { style: { margin: 0, fontSize: 16 } }, t('ruleOutcomesAndEvidence')),
        preview.weighted_scenario && h(WeightedRegion, { preview }),
        preview.weighted_scenario && action(t('addScenarioToChat'),
          () => addScenarioToChat(pin('tender_dev_preview', preview, 'preview')), !session),
        h('div', null, preview.observation_kind === 'COUNTERFACTUAL' ? t('counterfactualNotice') : t('observedNotice')),
        evaluation.native_execution && h('div', { 'data-testid': 'native-tender-execution', style: mono },
          t('localExecution') + evaluation.native_execution.host_platform + ' · ' + evaluation.native_execution.implementation + ' · ' + preview.evaluation.evaluation_hash),
        !evaluation.native_execution && h('div', null, t('reopenedReviewPins')),
        h('details', null, h('summary', null, t('executionReceipt')),
          h('pre', { 'data-testid': 'native-tender-receipt', style: { ...mono, whiteSpace: 'pre-wrap' } },
            json({ authority: WARNING, preview_pin: pin('tender_dev_preview', preview, 'preview'),
              model_pin: preview.model_binding.model_pin, binding_hash: preview.model_binding.binding_hash,
              source_version: preview.model_binding.source_version, source_hash: preview.model_binding.source_hash,
              observations: preview.observed_facts.facts, core_source: evaluation.core_source || null, native_execution: evaluation.native_execution }))),
        h(MissingBasis, { projection: preview.missing_basis }),
        ...preview.evaluation.rule_evaluations.map(rule => h('details', { key: rule.rule_id, 'data-testid': 'native-rule-' + rule.rule_id },
          h('summary', { style: { cursor: 'pointer', paddingBlock: 8 } }, rule.rule_id + ' — ' + rule.outcome),
          h('pre', { style: { ...mono, whiteSpace: 'pre-wrap' } }, json(rule)),
          h('h3', null, t('sourceLawAndRuleLineage')),
          ...preview.model_binding.source_evidence.filter(s => preview.model_binding.rules.find(r => r.rule_id === rule.rule_id)?.evidence_refs.includes(s.evidence.evidenceRef))
            .map(s => h('section', { key: s.evidence.evidenceRef, style: stack },
              h('blockquote', { style: quoteStyle }, s.location.exactText || ''),
              h('div', { style: mono }, s.evidence.evidenceRef),
              h('pre', { style: { ...mono, whiteSpace: 'pre-wrap' } }, json({ source: s.identity, location: s.location, rule: preview.model_binding.rules.find(r => r.rule_id === rule.rule_id) })))))),
        !preview.weighted_scenario && select(t('reviewerDisposition'), disposition, [['LEAVE_UNRESOLVED', t('leaveUnresolved')], ['REQUEST_MATERIAL', t('requestMaterial')]], setDisposition, busy),
        !preview.weighted_scenario && disposition === 'REQUEST_MATERIAL' && field(t('requestedMaterial'), h(Textarea, { 'aria-label': t('requestedMaterial'), value: requestedMaterial, disabled: busy, onChange: e => setRequestedMaterial(e.target.value) })),
        !preview.weighted_scenario && field(t('advisoryNote'), h(Textarea, { 'aria-label': t('nativeAdvisoryNote'), value: note, disabled: busy, style: { minHeight: 140 }, onChange: e => setNote(e.target.value) })),
        !preview.weighted_scenario && action(t('saveDevelopmentReview'), () => perform(async live => {
          const value = await api('/save', { method: 'POST', body: { preview_pin: pin('tender_dev_preview', preview, 'preview'),
            user_note: note, action: disposition, requested_material: requestedMaterial, expected_head_pin: record ? pin('tender_review_record', record, 'record') : null } })
          if (live()) { setRecord(value); setStatus(['reviewSaved']); setReport(null) }
        }), !note || (disposition === 'REQUEST_MATERIAL' && !requestedMaterial.trim()) || !item || !sameSubject(preview.subject, item.subject))),
      record && h('section', { style: stack, 'data-testid': 'native-tender-record' },
        h('h2', { style: { margin: 0, fontSize: 16 } }, t('savedReview')),
        h('div', { style: mono }, record.record_ref + ' · ' + record.record_hash),
        h(pluginSdk.ReviewSummary, {
          judgment: h('div', null, t('author') + record.recorded_by + ' · ' + record.recorded_at,
            record.user_note && h('p', { style: quoteStyle }, record.user_note)),
          proposal: record.action === 'PROPOSE_CHANGE' && h('div', { 'data-testid': 'native-tender-saved-proposal' },
            h('h3', null, t('proposedCorrection')),
            h('p', { style: quoteStyle }, record.proposed_replacement)),
          status: record.action === 'PROPOSE_CHANGE' && t('correctionImpactUnknown'),
        }),
        action(t('reopenSavedReview'), () => perform(async live => {
          const value = await api('/reopen', { method: 'POST', body: pin('tender_review_record', record, 'record') })
          if (live()) { setRecord(value); setNote(value.user_note); setDisposition(value.action); setRequestedMaterial(value.requested_material); setEvaluation({ preview: value.dev_preview_snapshot, native_execution: null }); setStatus(['savedReviewReopened']) }
        })),
        (managed || record.dev_preview_pin) && action(t('generateDevelopmentReport'), () => perform(async live => {
          const value = await api('/report', { method: 'POST', body: pin('tender_review_record', record, 'record') })
          if (!live()) return
          setReport(value)
          setStatus(['reportSaved'])
          if (managed && reviewRole === 'author' && record.action === 'PROPOSE_CHANGE' &&
              item && sameSubject(record.subject, item.subject)) {
            setRevisionBasis({
              session, sourceHash: context.source_hash, quote: item.exact_quote,
              link: {
                schema_version: 'tender_document_revision_link.v1',
                predecessor_report_pin: pin('tender_review_report', value, 'report'),
                proposal_record_pin: pin('tender_review_record', record, 'record'),
              },
            })
          }
        }))),
      report && h('section', { ref: reportPane, tabIndex: -1, style: stack, 'data-testid': 'native-tender-report' },
        h('h2', { style: { margin: 0, fontSize: 16 } }, t(sourceGroundedReport ? 'sourceGroundedReport' : report.document_decision ? 'proposedDocumentDecision' : 'annotatedDocx')),
        h('p', null, t('frozenReport')),
        sourceGroundedReport && h('p', null, t('sourceGroundedReportLimit')),
        report.document_revision && report.legal_verification_status === 'UNAVAILABLE_NO_ELIGIBLE_LAW_PACK'
          && h('p', { role: 'status' }, t('noEligibleLawPack')),
        report.document_decision && h('section', { style: stack },
          h('p', { style: { ...quoteStyle, whiteSpace: 'pre-wrap' } }, report.document_decision.answer),
          report.document_decision.unresolved_questions.length > 0 && h('div', null,
            h('h3', null, t('documentDecisionUnknowns')),
            h('ul', null, ...report.document_decision.unresolved_questions.map(question => h('li', { key: question }, question)))),
          h('details', null, h('summary', null, t('documentDecisionEvidence')),
            h('ul', null, ...report.document_decision.evidence.map(source =>
              h('li', { key: source.artifact_ref }, h('code', { style: quoteStyle }, source.artifact_ref)))))),
        reportContributions.length > 0 && h('section', { style: stack },
          h('h3', null, t('documentDecisionContributions')),
          h('ul', null, ...reportContributions.map(parent =>
            h('li', { key: parent.basis.artifact_ref },
              data.document_clause_start && h('label', null,
                h('input', { type: 'checkbox', checked: checkedContributions.includes(parent.key),
                  disabled: busy, onChange: event => setSelectedContributions({ report: report.report_ref,
                    keys: event.target.checked ? [...checkedContributions, parent.key]
                      : checkedContributions.filter(key => key !== parent.key) }) }), parent.title),
              action(parent.title, () => openContribution(parent.key))))),
          data.document_clause_start && h('div', { style: stack },
            field(t('combinedReviewQuestion'), h(Textarea, {
              'aria-label': t('combinedReviewQuestion'), maxLength: 2000, value: combinedQuestion,
              disabled: busy, onChange: event => setCombinedQuestion(event.target.value)
            })),
            action(t('combineClauseConversations'), combineClauseConversations,
              checkedContributions.length !== 2 || !combinedQuestion.trim()),
            combinedAnswer?.session === session && combinedAnswer.report === report.report_ref &&
              h('section', null, h('h3', null, t('proposedDocumentDecision')),
                h('p', { style: { ...quoteStyle, whiteSpace: 'pre-wrap' } }, combinedAnswer.value.message),
                action(t('saveCombinedClauseReview'), saveCombinedClauseReview)))),
        reportRelease && h('dl', { style: stack, 'data-testid': 'native-tender-report-pack-version' },
          h('dt', null, t('reportLawPackVersion')),
          h('dd', { style: { margin: 0 } }, h('code', { style: quoteStyle }, reportRelease.artifact_hash)),
          otherIncludedVersion && h('dt', null, t('currentIncludedPackVersion', otherIncludedVersion.version)),
          otherIncludedVersion && h('dd', { style: { margin: 0 } }, h('code', { style: quoteStyle }, otherIncludedVersion.release_pin.artifact_hash))),
        otherIncludedVersion && h('p', null, t('packVersionImpactUnknown')),
        reportAdvisory && h('div', { style: stack },
          h('blockquote', { style: quoteStyle }, citedTarget.exact_quote),
          (citedSourceMatches || (managed && hasCitedOccurrence && !historicalSource))
            ? action(t('openCitedTenderOriginal'), openCitedOriginal, false, 'outline')
            : h('p', { role: 'status' }, t('reportSourceUnavailable')),
          h('details', null, h('summary', null, t('registeredLaw')),
            ...reportAdvisory.legal_sections.map(section => h('figure', { key: section.stable_locator },
              h('figcaption', null, section.stable_locator),
              h('blockquote', { style: quoteStyle }, section.text))))),
        ...report.records.map(r => h('section', { key: r.record_ref, style: stack },
          h('blockquote', { style: quoteStyle }, r.exact_quote),
          r.user_note && h('p', { style: quoteStyle }, r.user_note),
          sourceGroundedReport && (r.supporting_citations || []).map(citation => h('figure', {
            key: citation.preparation_pin.artifact_hash + ':' + citation.subject.evidence_ref
          },
          h('figcaption', null, citation.source_identity.originalName, ' · ', citation.provision_label),
          h('blockquote', { style: quoteStyle }, citation.exact_quote))),
          r.action === 'PROPOSE_CHANGE' && h('div', { 'data-testid': 'native-tender-correction' },
            h('h3', null, t('proposedCorrection')),
            r.proposed_replacement && h('p', { style: quoteStyle }, r.proposed_replacement),
            h('p', null, t('correctionImpactUnknown'))))),
        h('div', { style: mono }, report.report_ref + ' · ' + report.report_hash),
        h('div', { style: { display: 'flex', flexWrap: 'wrap', gap: 8 } },
          action(t('reopenSavedReport'), () => perform(async live => {
            const value = await api('/reopen', { method: 'POST', body: pin('tender_review_report', report, 'report') })
            if (live()) { setReport(value); setStatus(['savedReportReopened']) }
          }), false, 'outline'),
          !report.document_decision && (!sourceGroundedReport || managed) &&
          action(t(sourceGroundedReport ? 'downloadReportJson' : 'exportAnnotatedDocx'), () => perform(async live => {
            const route = sourceGroundedReport ? '/export-report-json' : '/export'
            const value = await api(route, { method: 'POST', body: pin('tender_review_report', report, 'report') })
            if (!live()) return
            const bytes = Uint8Array.from(atob(value.content_base64), c => c.charCodeAt(0))
            const url = URL.createObjectURL(new Blob([bytes], { type: value.media_type }))
            const link = document.createElement('a'); link.href = url; link.download = value.filename
            document.body.appendChild(link); link.click(); link.remove()
            setTimeout(() => URL.revokeObjectURL(url), 60000)
            setStatus([sourceGroundedReport ? 'reportJsonDownloaded' : 'docxDownload', value.content_hash])
          })))),
      h('details', null, h('summary', null, t('reportHistory')),
        ...(context.reports || []).filter(r => r.coverage === 'MANUAL_RECORDED_SCOPE_AUTOMATION_NOT_RUN'
          || r.coverage === 'SOURCE_GROUNDED_ADVICE_RECORDED_NATIVE_INSPECTION_NOT_RUN'
          || r.records?.some(v => v.dev_preview_pin) || r.admitted_advisory || r.document_decision).map(r => h('div', { key: r.report_ref, style: { marginBlock: 8 } },
          action(r.recorded_at + ' · ' + r.report_ref.slice(-12), () => perform(async live => {
            const value = await api('/reopen', { method: 'POST', body: pin('tender_review_report', r, 'report') })
            if (live()) { setReport(value); setStatus(['historicalReport']) }
          })))),
        managed && action(t('loadPriorReports'), loadPriorReports, false, 'outline'),
        priorReportItems?.length === 0 && h('p', { role: 'status' }, t('noPriorReports')),
        ...(priorReportItems ?? []).map(({ report_pin, recorded_at }) => h('div', { key: report_pin.artifact_ref },
          action(t('openPriorReport') + recorded_at + ' · ' + report_pin.artifact_ref.slice(-12),
            () => perform(async live => {
              const value = await api('/reopen', { method: 'POST', body: report_pin })
              if (live()) { setReport(value); setReportSource(null); setStatus(['historicalReport']) }
            }))))),
      canCompareScenarios && h('details', null, h('summary', null, t('savedScenarios')),
        activeScenarioHistory?.failed && h('p', { role: 'status' }, t('scenarioHistoryUnavailable')),
        ...previews.filter(saved => saved.weighted_scenario).map(saved =>
          h('div', { key: saved.preview_ref }, action(saved.recorded_at + ' · ' + saved.preview_ref.slice(-12),
            () => reopenScenario(saved))))),
      h('details', null, h('summary', null, t('reviewHistory')),
        ...(context.records || []).filter(r => r.dev_preview_pin).map(r => h('div', { key: r.record_ref, style: { marginBlock: 8 } },
          action(r.recorded_at + ' · ' + r.record_ref.slice(-12), () => perform(async live => {
            const value = await api('/reopen', { method: 'POST', body: pin('tender_review_record', r, 'record') })
            if (live()) {
              setRecord(value); setNote(value.user_note); setReport(null)
              setItem(allItems.find(i => sameSubject(i.subject, value.subject)) || null)
              setEvaluation({ preview: value.dev_preview_snapshot, native_execution: null })
            }
          })))))))
}

export default {
  id: 'tender_journey',
  name: 'Tender Law Review',
  description: 'Download and execute published admitted Tender Law Knowledge Packs with evidence-linked reports and annotated DOCX.',
  defaultEnabled: true,
  register(ctx) {
    ctx.i18n.register(LOCALES)
    const t = ctx.i18n.t
    ctx.registerMany([
      { id: 'assets-page', area: ROUTES_AREA, data: { path: '/knowledge-assets' }, render: () => h(TenderPage, { rest: ctx.rest, view: 'overview' }) },
      { id: 'documents-page', area: ROUTES_AREA, data: { path: '/knowledge-documents' }, render: () => h(TenderPage, { rest: ctx.rest, view: 'documents' }) },
      { id: 'law-packs-page', area: ROUTES_AREA, data: { path: '/knowledge-law-packs' }, render: () => h(TenderPage, { rest: ctx.rest, view: 'law-packs' }) },
      { id: 'page', area: ROUTES_AREA, data: { path: '/tender-law-review' }, render: () => h(TenderPage, { rest: ctx.rest }) }
    ])
    const registerLabels = () => ctx.registerMany([
      {
        id: 'workbench-documents',
        area: 'interactionWorkbenchView',
        title: t('documents'),
        render: () => h(TenderPage, { rest: ctx.rest, view: 'documents' }),
      },
      { id: 'assets-nav', area: SIDEBAR_NAV_AREA, data: { icon: 'law', label: t('assets'), path: '/knowledge-assets' } },
      { id: 'documents-nav', area: SIDEBAR_NAV_AREA, data: { icon: 'file', label: t('documents'), path: '/knowledge-documents' } },
      { id: 'law-packs-nav', area: SIDEBAR_NAV_AREA, data: { icon: 'law', label: t('packs'), path: '/knowledge-law-packs' } },
      { id: 'nav', area: SIDEBAR_NAV_AREA, data: { icon: 'law', label: t('tenderLawReview'), path: '/tender-law-review' } },
      { id: 'open', area: PALETTE_AREA, data: { id: 'tender-law-review.open', label: t('openTenderLawReview'), keywords: ['tender', 'law', 'knowledge pack', 'review'], run: () => host.navigate('/tender-law-review') } }
    ])
    let disposeLabels = registerLabels()
    ctx.i18n.onLocaleChange(() => {
      disposeLabels()
      disposeLabels = registerLabels()
    })
  }
}
