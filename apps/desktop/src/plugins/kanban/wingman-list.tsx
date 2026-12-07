import { type ColumnDef, flexRender, getCoreRowModel, getExpandedRowModel, getGroupedRowModel, getSortedRowModel, useReactTable } from '@tanstack/react-table'
import { type ReactNode, useMemo } from 'react'

type TableItem = { id: string; goal: string; result: string; owner: string; commitment: string; attention: string }

export type WorkListGrouping = 'none' | 'attention' | 'owner'

export function WingmanList({
  items,
  selectedId,
  zh,
  grouping,
  attentionLabels,
  renderActions,
  onSelect
}: {
  items: TableItem[]
  selectedId: string
  zh: boolean
  grouping: WorkListGrouping
  attentionLabels: Record<string, string>
  renderActions: (id: string) => ReactNode
  onSelect: (id: string) => void
}) {
  const columns = useMemo<ColumnDef<TableItem>[]>(
    () => [
      { accessorKey: 'goal', header: zh ? '责任' : 'Responsibility' },
      { accessorKey: 'result', header: zh ? '结果' : 'Effect' },
      { accessorKey: 'owner', header: zh ? '责任人' : 'Owner' },
      { accessorKey: 'commitment', header: zh ? '承诺 / 截止时间' : 'Due / commitment' },
      { accessorKey: 'attention' },
      { id: 'actions', header: zh ? '操作' : 'Actions', enableSorting: false }
    ],
    [zh]
  )

  const groupColumns = useMemo(() => grouping === 'none' ? [] : [grouping], [grouping])

  const table = useReactTable({
    data: items,
    columns,
    getRowId: item => item.id,
    getCoreRowModel: getCoreRowModel(),
    getSortedRowModel: getSortedRowModel(),
    getGroupedRowModel: getGroupedRowModel(),
    getExpandedRowModel: getExpandedRowModel(),
    groupedColumnMode: false,
    state: { grouping: groupColumns, columnVisibility: { attention: false }, expanded: true }
  })

  return (
    <table
      aria-label={zh ? '责任列表' : 'Responsibilities'}
      className="w-full text-left text-xs [&_th]:px-3 [&_th]:py-2 [&_td]:px-3 [&_td]:py-2 [&_tr]:border-b [&_tr]:border-(--ui-stroke-quaternary) [&_tr[data-state=selected]]:bg-(--ui-bg-elevated)"
    >
      <thead className="sticky top-0 z-10 bg-(--ui-bg-elevated)">
        {table.getHeaderGroups().map(group => (
          <tr key={group.id}>
            {group.headers.map(header => {
              const sort = header.column.getIsSorted()

              return (
                <th
                  aria-sort={sort === 'asc' ? 'ascending' : sort === 'desc' ? 'descending' : 'none'}
                  key={header.id}
                  scope="col"
                >
                  {header.column.getCanSort() ? (
                    <button
                      className="text-left font-medium hover:underline focus-visible:outline"
                      onClick={header.column.getToggleSortingHandler()}
                      type="button"
                    >
                      {flexRender(header.column.columnDef.header, header.getContext())}
                      {sort && <span aria-hidden>{sort === 'asc' ? ' ↑' : ' ↓'}</span>}
                    </button>
                  ) : (
                    <span className="sr-only">{flexRender(header.column.columnDef.header, header.getContext())}</span>
                  )}
                </th>
              )
            })}
          </tr>
        ))}
      </thead>
      <tbody>
        {table.getRowModel().rows.map(row => row.getIsGrouped() ? (
          <tr key={row.id}>
            <td className="bg-(--ui-bg-quinary) font-medium" colSpan={table.getVisibleLeafColumns().length}>
              {row.groupingColumnId === 'attention'
                ? attentionLabels[row.getValue<string>('attention')]
                : row.getValue<string>('owner') || attentionLabels.unassigned}{' '}
              <span className="tabular-nums">{row.subRows.length}</span>
            </td>
          </tr>
        ) : (
          <tr data-state={row.id === selectedId ? 'selected' : undefined} key={row.id} onClick={() => onSelect(row.id)}>
            {row.getVisibleCells().map(cell => (
              <td key={cell.id} onClick={cell.column.id === 'actions' ? event => event.stopPropagation() : undefined}>
                {cell.column.id === 'goal' ? (
                  <button
                    aria-pressed={row.id === selectedId}
                    className="text-left underline focus-visible:outline"
                    onClick={event => {
                      event.stopPropagation()
                      onSelect(row.id)
                    }}
                    type="button"
                  >
                    {row.original.goal}
                  </button>
                ) : cell.column.id === 'actions' ? (
                  renderActions(row.id)
                ) : cell.column.id === 'owner' ? (
                  row.original.owner || attentionLabels.unassigned
                ) : cell.column.id === 'commitment' ? (
                  row.original.commitment || (zh ? '未设置' : 'Not set')
                ) : (
                  <>
                    {row.original.result}
                    {row.original.attention === 'needs-you' && <span className="block">{attentionLabels['needs-you']}</span>}
                  </>
                )}
              </td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  )
}
