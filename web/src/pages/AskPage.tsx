import { useEffect, useRef, useState } from 'react'
import { ArrowUp, Bot, MessageSquarePlus, Send, SlidersHorizontal, User } from 'lucide-react'

import { ApiError, listDocuments, postQuery } from '../api'
import { AssistantMessage } from '../components/AssistantMessage'
import { DocumentFilter } from '../components/DocumentFilter'
import { ErrorAlert } from '../components/ErrorAlert'
import { SourcesDrawer } from '../components/SourcesDrawer'
import type { DocumentMeta, QueryResponse, TraceContext } from '../types'

interface ChatMessage {
  id: number
  role: 'user' | 'assistant'
  text?: string
  result?: QueryResponse
  error?: ApiError
  pending?: boolean
}

interface DrawerState {
  citations: QueryResponse['citations']
  activeIndex: number | null
}

const EXAMPLES = [
  'What is the refund window?',
  'Summarise the key policy obligations.',
  'Which documents mention data retention?',
]

interface AskPageProps {
  onOpenTrace: (traceId: string, context?: TraceContext) => void
}

export function AskPage({ onOpenTrace }: AskPageProps) {
  const [draft, setDraft] = useState('')
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [documents, setDocuments] = useState<DocumentMeta[]>([])
  const [documentsError, setDocumentsError] = useState<string | null>(null)
  const [selectedDocs, setSelectedDocs] = useState<string[]>([])
  const [topK, setTopK] = useState(6)
  const [autoTopK, setAutoTopK] = useState(true)
  const [drawer, setDrawer] = useState<DrawerState | null>(null)

  const nextId = useRef(0)
  const endRef = useRef<HTMLDivElement>(null)
  const textareaRef = useRef<HTMLTextAreaElement>(null)

  const pending = messages.some((message) => message.pending)

  useEffect(() => {
    let active = true
    listDocuments()
      .then((items) => {
        if (active) setDocuments(items)
      })
      .catch((cause: unknown) => {
        if (active) {
          setDocumentsError(cause instanceof Error ? cause.message : 'Could not load documents')
        }
      })
    return () => {
      active = false
    }
  }, [])

  useEffect(() => {
    endRef.current?.scrollIntoView({ block: 'end' })
  }, [messages])

  useEffect(() => {
    const element = textareaRef.current
    if (!element) return
    element.style.height = 'auto'
    element.style.height = `${Math.min(element.scrollHeight, 160)}px`
  }, [draft])

  const submit = async (raw?: string) => {
    const query = (raw ?? draft).trim()
    if (!query || pending) return

    const assistantId = nextId.current++
    const userId = nextId.current++
    setDraft('')
    setMessages((previous) => [
      ...previous,
      { id: userId, role: 'user', text: query },
      { id: assistantId, role: 'assistant', pending: true },
    ])

    try {
      const result = await postQuery({
        query,
        top_k: autoTopK ? null : topK,
        doc_ids: selectedDocs.length > 0 ? selectedDocs : null,
        stream: false,
      })
      setMessages((previous) =>
        previous.map((message) =>
          message.id === assistantId
            ? { id: assistantId, role: 'assistant', result }
            : message,
        ),
      )
    } catch (cause) {
      const error =
        cause instanceof ApiError
          ? cause
          : new ApiError(0, 'client_error', cause instanceof Error ? cause.message : 'Unexpected error')
      setMessages((previous) =>
        previous.map((message) =>
          message.id === assistantId ? { id: assistantId, role: 'assistant', error } : message,
        ),
      )
    }
  }

  const openSources = (citations: QueryResponse['citations'], index: number) => {
    setDrawer({ citations, activeIndex: index })
  }

  return (
    <div className="flex h-[calc(100dvh-4rem)] min-h-[32rem] flex-col">
      {/* Query controls */}
      <div className="shrink-0 border-b border-border bg-bg px-4 py-3 sm:px-6">
        <div className="mx-auto flex max-w-3xl flex-wrap items-center gap-3">
          <span className="flex items-center gap-1.5 text-xs text-muted">
            <SlidersHorizontal size={13} strokeWidth={1.8} />
            Controls
          </span>

          <div className="flex items-center gap-2.5 rounded-lg border border-border bg-panel px-3 py-1.5">
            <label htmlFor="top-k" className="text-xs text-muted">
              Top K
            </label>
            <input
              id="top-k"
              type="range"
              min={1}
              max={20}
              value={topK}
              disabled={autoTopK}
              onChange={(event) => setTopK(Number(event.target.value))}
              className="h-1 w-24 cursor-pointer accent-accent disabled:cursor-not-allowed disabled:opacity-40"
            />
            <span className="w-6 text-right font-mono text-xs tabular-nums text-text/90">
              {autoTopK ? '—' : topK}
            </span>
            <button
              type="button"
              onClick={() => setAutoTopK((value) => !value)}
              aria-pressed={autoTopK}
              className={`rounded-md border px-1.5 py-0.5 text-[10px] transition-colors ${
                autoTopK
                  ? 'border-accent/40 bg-accent/10 text-accent'
                  : 'border-border text-muted hover:text-text'
              }`}
            >
              Auto
            </button>
          </div>

          <DocumentFilter
            documents={documents}
            selected={selectedDocs}
            onChange={setSelectedDocs}
          />

          <button
            type="button"
            onClick={() => {
              setMessages([])
              setDrawer(null)
            }}
            disabled={messages.length === 0}
            className="ml-auto flex items-center gap-1.5 rounded-lg border border-border bg-panel px-2.5 py-2 text-xs text-muted transition-colors hover:text-text disabled:cursor-not-allowed disabled:opacity-40"
          >
            <MessageSquarePlus size={13} strokeWidth={1.8} />
            New chat
          </button>
        </div>
        {documentsError && (
          <p className="mx-auto mt-2 max-w-3xl text-[11px] text-muted">
            Document filter unavailable: {documentsError}
          </p>
        )}
      </div>

      {/* Conversation */}
      <div className="flex-1 overflow-y-auto px-4 py-6 sm:px-6">
        <div className="mx-auto max-w-3xl space-y-5">
          {messages.length === 0 ? (
            <div className="rounded-2xl border border-border bg-panel p-6 sm:p-8">
              <div className="flex h-10 w-10 items-center justify-center rounded-lg border border-accent/25 bg-accent/10 text-accent">
                <Bot size={19} strokeWidth={1.8} />
              </div>
              <h2 className="mt-4 text-base font-semibold text-text">
                Ask a question about your documents
              </h2>
              <p className="mt-1.5 max-w-xl text-sm leading-relaxed text-muted">
                Answers are grounded in retrieved passages and every claim carries a source. If the
                evidence is not there, Nexora will say so instead of guessing.
              </p>
              {documents.length === 0 && (
                <p className="mt-4 rounded-lg border border-border bg-raised/60 px-3 py-2.5 text-xs text-muted">
                  No documents are indexed yet. Seed the corpus with{' '}
                  <code className="font-mono text-accent">make demo</code> to get useful answers.
                </p>
              )}
              <div className="mt-5 flex flex-wrap gap-2">
                {EXAMPLES.map((example) => (
                  <button
                    key={example}
                    type="button"
                    onClick={() => void submit(example)}
                    className="rounded-full border border-border bg-raised/60 px-3 py-1.5 text-xs text-muted transition-colors hover:border-accent/40 hover:text-text"
                  >
                    {example}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            messages.map((message) =>
              message.role === 'user' ? (
                <div key={message.id} className="flex justify-end gap-3">
                  <div className="max-w-[85%] rounded-2xl rounded-br-sm border border-border bg-raised px-3.5 py-2.5 text-sm leading-relaxed text-text">
                    {message.text}
                  </div>
                  <span className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border border-border bg-panel text-muted">
                    <User size={14} strokeWidth={1.8} />
                  </span>
                </div>
              ) : (
                <div key={message.id} className="flex gap-3">
                  <span className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border border-accent/25 bg-accent/10 text-accent">
                    <Bot size={14} strokeWidth={1.8} />
                  </span>
                  <div className="min-w-0 flex-1 rounded-2xl rounded-tl-sm border border-border bg-panel px-4 py-3.5">
                    {message.pending && (
                      <div className="flex items-center gap-2 text-sm text-muted">
                        <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-accent" />
                        Retrieving evidence and drafting an answer…
                      </div>
                    )}
                    {message.result && (
                      <AssistantMessage
                        result={message.result}
                        onOpenSources={(index) => openSources(message.result!.citations, index)}
                        onOpenTrace={onOpenTrace}
                      />
                    )}
                    {message.error && <ErrorAlert error={message.error} />}
                  </div>
                </div>
              ),
            )
          )}
          <div ref={endRef} />
        </div>
      </div>

      {/* Composer */}
      <div className="shrink-0 border-t border-border bg-bg px-4 py-3 sm:px-6">
        <form
          onSubmit={(event) => {
            event.preventDefault()
            void submit()
          }}
          className="mx-auto flex max-w-3xl items-end gap-2 rounded-xl border border-border bg-panel p-2 focus-within:border-accent/40"
        >
          <textarea
            ref={textareaRef}
            value={draft}
            rows={1}
            onChange={(event) => setDraft(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === 'Enter' && !event.shiftKey) {
                event.preventDefault()
                void submit()
              }
            }}
            placeholder="Ask about your documents…"
            aria-label="Question"
            className="max-h-40 min-h-[2rem] flex-1 resize-none bg-transparent px-2 py-1.5 text-sm text-text placeholder:text-muted/70 focus:outline-none"
          />
          <button
            type="submit"
            disabled={!draft.trim() || pending}
            aria-label="Send question"
            className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-accent text-bg transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-30"
          >
            {pending ? <Send size={15} /> : <ArrowUp size={16} strokeWidth={2.2} />}
          </button>
        </form>
        <p className="mx-auto mt-2 max-w-3xl text-center text-[11px] text-muted/70">
          Enter to send · Shift+Enter for a new line · answers may be incomplete, check the sources
        </p>
      </div>

      {drawer && (
        <SourcesDrawer
          citations={drawer.citations}
          activeIndex={drawer.activeIndex}
          onClose={() => setDrawer(null)}
        />
      )}
    </div>
  )
}
