export function href(path: string, params: Record<string, string>) {
  return path + '?' + new URLSearchParams(params)
}
