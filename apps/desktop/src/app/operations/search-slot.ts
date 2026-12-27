import { createContext } from 'react'

/** The native Cron owner keeps the query. Only placement is allocated here. */
export const LocalSearchSlot = createContext<HTMLElement | null>(null)
