import { useDevMode } from './preferences'
import { copy } from './copy'
import { type ReactNode } from 'react'
export function DevOnly({ children }: { children: ReactNode }) {
  return useDevMode().active ? <>{children}</> : null
}
export function DevPanel({ title, data, children }: { title: string; data?: unknown; children?: ReactNode }) {
  return (
    <DevOnly>
      <section className="dev">
        <small>{copy.developer}</small>
        <h2>{title}</h2>
        {children}
        {data != null && (
          <details>
            <summary>{copy.inspectRawData}</summary>
            <pre>{JSON.stringify(data, null, 2)}</pre>
          </details>
        )}
      </section>
    </DevOnly>
  )
}
