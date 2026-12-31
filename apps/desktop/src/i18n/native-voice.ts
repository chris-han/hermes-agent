import { NATIVE_MODEL_DISPLAY, NATIVE_MODEL_INVENTORY, type NativeAvailability, type NativePreparation, type NativeReason } from '@/lib/native-duplex-contract'

interface NativeCopy {
  liveSettings: string
  showMe: string
  guideMe: string
  dismiss: string
  guideHint: string
  engine: string
  newChat: string
  language: string
  follow: string
  zh: string
  en: string
  check: string
  stopTask: string
  keepTask: string
  checkSteer: string
  sendSteer: string
  skipSteer: string
  steerQueued: string
  steerUnavailable: string
  unclear: string
  inChat: string
  taskInChat: string
  controlHint: string
  reviewCancel: string
  delegateSubmitted: string
  delegateRejected: string
  delegateBusy: string
  stopReply: string
  preparing: Record<NativePreparation, string>
  opening: string
  startBlocked: string
  modelAvailable: string
  modelUnavailable: string
  modelUnknown: string
  reason: Record<NativeReason, string>
}

const english: NativeCopy = {
  liveSettings: 'Settings › Voice › Live', showMe: 'Show me', guideMe: 'Guide me', dismiss: 'Dismiss',
  guideHint: 'Select the highlighted shortcut to open Live settings.',
  engine: 'Local duplex', language: 'Language', follow: 'Follow UI language', zh: 'Chinese', en: 'English',
  newChat: 'Press the microphone to connect this new chat',
  checkSteer: 'Send this update to the current background task?', sendSteer: 'Send update', skipSteer: 'Skip',
  steerQueued: 'Update queued for the current task.',
  steerUnavailable: 'Update not sent. Check the task in Chat.',
  check: 'Stop the current background task?', stopTask: 'Stop task', keepTask: 'Keep running',
  unclear: 'I couldn’t hear that clearly. Please say it again.',
  inChat: 'Check Chat for the full reply or task status.',
  taskInChat: 'Stopping playback doesn’t cancel the task. Check its status in Chat.',
  controlHint: 'The task is in Chat. To change it, say what to change or use Chat.',
  reviewCancel: 'Review stop options',
  delegateSubmitted: 'Sent to Fidelis.', delegateRejected: 'Not sent to Fidelis. Please say it again or use Chat.',
  delegateBusy: 'Fidelis is still working. Use Chat to steer that task.',
  preparing: { inventory: 'Checking voice model', resources: 'Checking resources', model: 'Loading voice model' },
  stopReply: 'Stop the reply and keep listening', opening: 'Opening the microphone',
  startBlocked: 'Voice start is unavailable in this chat', modelAvailable: 'Model available',
  modelUnavailable: 'Model unavailable', modelUnknown: 'Model availability not verified',
  reason: {
    ready: 'Ready', starting: 'Getting ready', offline: 'Service disconnected',
    recoveryBlocked: 'Recovery paused after repeated worker failures',
    memory: 'Waiting for available memory', commit: 'Waiting for Windows commit space',
    vram: 'Waiting for GPU memory', disk: 'Insufficient disk space', pressure: 'Waiting for system load to ease',
    device: 'Audio model device unavailable', busy: 'In use by another session',
    revoked: 'This chat no longer has access', unsupported: 'Requires a supported local Windows gateway and model',
    language: 'Choose Chinese or English', microphone: 'Check microphone access and the selected device',
    openChat: 'Open a chat to use voice', overload: 'Audio fell behind. Start again when the system is ready.'
  }
}

const chinese: NativeCopy = {
  liveSettings: '设置 › 语音 › Live', showMe: '演示给我看', guideMe: '引导我', dismiss: '收起',
  guideHint: '选择高亮的快捷入口，打开 Live 设置。',
  engine: '本地全双工', language: '语言', follow: '跟随界面语言', zh: '中文', en: '英语',
  newChat: '点击麦克风连接新对话',
  checkSteer: '把这段补充发给当前后台任务吗？', sendSteer: '发送补充', skipSteer: '不发送',
  steerQueued: '补充已进入当前任务的处理队列。',
  steerUnavailable: '补充未发送，请在对话框中查看任务。',
  check: '要停止当前后台任务吗？', stopTask: '停止任务', keepTask: '继续运行',
  unclear: '没听清，请再说一次。', inChat: '请在对话中查看完整回复或任务状态。',
  taskInChat: '停止播报不会取消任务。请在对话中查看任务状态。',
  controlHint: '任务仍在对话中。要调整任务，请说出具体要求，或在对话中操作。',
  reviewCancel: '查看停止选项',
  delegateSubmitted: '已交给 Fidelis。', delegateRejected: '未提交给 Fidelis，请重新说明或使用对话框。',
  delegateBusy: 'Fidelis 正在处理任务，请通过对话框调整该任务。',
  preparing: { inventory: '正在校验语音模型', resources: '正在检查资源', model: '正在加载语音模型' },
  stopReply: '停止回复，继续聆听', opening: '正在打开麦克风',
  startBlocked: '当前对话无法启动语音', modelAvailable: '语音模型可用',
  modelUnavailable: '语音模型不可用', modelUnknown: '尚未核验语音模型可用性',
  reason: {
    ready: '已就绪', starting: '正在准备', offline: '本地服务已断开',
    recoveryBlocked: '多次语音工作进程故障，恢复已暂停',
    memory: '正在等待可用内存', commit: '正在等待 Windows 可提交内存', vram: '正在等待可用显存',
    disk: '磁盘空间不足', pressure: '正在等待系统负载下降', device: '语音模型设备不可用',
    busy: '其他会话正在使用', revoked: '当前对话的语音授权已失效', unsupported: '需要受支持的本地 Windows 网关和模型',
    language: '请选择中文或英语', microphone: '请检查麦克风权限和所选设备',
    openChat: '请先打开对话', overload: '音频处理延迟过高，请在就绪后重新开始。'
  }
}

export function nativeCopy(locale: string): NativeCopy {
  return /^zh(?:[-_]|$)/i.test(locale) ? chinese : english
}

function modelDisplay(view: NativeAvailability, engine: string) {
  // The configured native route has a display name even before supply is
  // verified. An explicitly different inventory is never called the 4B model.
  if (!view.model || view.model === NATIVE_MODEL_INVENTORY) { return NATIVE_MODEL_DISPLAY }

  return view.displayName || engine
}

export function nativeLabel(locale: string, view: NativeAvailability & { canAttach?: boolean; warning?: 'microphone' | 'overload' }) {
  const c = nativeCopy(locale)
  const lang = view.language ? ' · ' + c[view.language] : ''

  return modelDisplay(view, c.engine) + ' · ' + (view.canAttach ? c.newChat : c.reason[view.warning ?? view.reason]) + lang
}

export function nativeModelLabel(locale: string, view: NativeAvailability & { warning?: 'microphone' | 'overload' }) {
  const c = nativeCopy(locale)

  const model = view.modelAvailability === 'available' ? c.modelAvailable
    : view.modelAvailability === 'unavailable' ? c.modelUnavailable : c.modelUnknown

  return modelDisplay(view, c.engine) + ' · ' + model + ' · ' + c.reason[view.warning ?? view.reason]
}
