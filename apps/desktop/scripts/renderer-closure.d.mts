type Output = { type: 'asset'; fileName: string } |
  { type: 'chunk'; fileName: string; modules: object; code: string }
export declare function assertRendererClosure(outputs: Output[]): void
