const en = {
  stored: 'Stored locally',
  empty: 'Not configured',
  configure: 'Configure locally',
  save: 'Save in local Vault',
  cancel: 'Cancel',
  saved: 'Saved locally',
  invalid: 'Check the format of both fields.',
  unknown: 'Save unconfirmed. Check local status before another edit.',
  manual: 'Enter both values here only. Saving does not verify the account or upload an article.',
  title: 'WeChat Official Account API',
  guide: 'Select your account on the WeChat Official Accounts Platform. Find AppID and AppSecret in developer settings. Never paste either in chat. Use only the dedicated local form when available.',
  openVault: 'Open Vault settings',
  status: 'Cannot verify setup',
  check: 'Check connector',
  checking: 'Checking connector…',
  checked: 'Connector verified for this project.',
  checkFailed: 'Could not verify this connector.',
  limited: 'This checks the installed connector only. Protected entry and API upload are unavailable. Browser drafts do not require these credentials.',
  help: 'In the WeChat Official Accounts Platform, choose the intended account and open its developer settings to locate AppID and AppSecret. This connection cannot verify the installed connector and signed workspace together. Do not enter either value in chat or as a saved login. API upload is disabled. Browser drafts do not require these credentials.'
}

const zh = {
  stored: '本机已配置',
  empty: '尚未配置',
  configure: '本机配置',
  save: '保存到本机保险库',
  cancel: '取消',
  saved: '已在本机保存',
  invalid: '请检查两项内容的格式。',
  unknown: '无法确认保存结果，请先查看本机状态。',
  manual: '仅在此处填写两项信息。保存不会验证账号或上传文章。',
  title: '微信公众号 API',
  guide: '在微信公众平台选择目标公众号，进入开发设置查看 AppID 和 AppSecret。请勿将这两项粘贴到聊天中。仅在本机专用表单可用时填写。',
  openVault: '查看保险库设置',
  status: '无法核验配置',
  check: '核验连接器',
  checking: '正在核验连接器…',
  checked: '已核验当前项目的连接器。',
  checkFailed: '无法核验此连接器。',
  limited: '这里只核验已安装的连接器。受保护的输入和 API 上传暂不可用。浏览器保存草稿无需这两项凭据。',
  help: '在微信公众平台选择目标公众号，在开发设置中查找 AppID 和 AppSecret。当前连接无法同时核验已安装的连接器和登录工作区。请勿在聊天或保存登录信息时输入这两项。API 上传已停用。浏览器保存草稿无需这两项凭据。'
}

const hant = {
  stored: '本機已設定',
  empty: '尚未設定',
  configure: '本機設定',
  save: '儲存至本機保險庫',
  cancel: '取消',
  saved: '已在本機儲存',
  invalid: '請檢查兩項內容的格式。',
  unknown: '無法確認儲存結果，請先查看本機狀態。',
  manual: '僅在此處填寫兩項資訊。儲存不會驗證帳號或上傳文章。',
  title: '微信公眾號 API',
  guide: '在微信公眾平台選擇目標公眾號，進入開發設定查看 AppID 和 AppSecret。請勿將這兩項貼到聊天中。僅在本機專用表單可用時填寫。',
  openVault: '查看保險庫設定',
  status: '無法核驗設定',
  check: '核驗連接器',
  checking: '正在核驗連接器…',
  checked: '已核驗目前專案的連接器。',
  checkFailed: '無法核驗此連接器。',
  limited: '這裡只核驗已安裝的連接器。受保護的輸入和 API 上傳暫不可用。瀏覽器儲存草稿無需這兩項憑證。',
  help: '在微信公眾平台選擇目標公眾號，在開發設定中尋找 AppID 和 AppSecret。目前連線無法同時核驗已安裝的連接器和登入工作區。請勿在聊天或儲存登入資料時輸入這兩項。API 上傳已停用。瀏覽器儲存草稿無需這兩項憑證。'
}

export function publishingSetupCopy(locale: string): typeof en {
  return /^zh[-_]hant|^zh[-_](tw|hk)/i.test(locale) ? hant : /^zh/i.test(locale) ? zh : en
}
