Это критический этап, где вся мощь нашего RAG-пайплайна встречается с реальностью: уставшим оператором, у которого есть менее 1 секунды, чтобы прочитать подсказку и помочь клиенту. 

Мы не будем делать "просто веб-страницу". Мы создадим **изолированный Web Component (React)**, который можно внедрить поверх интерфейса Битрикс24 (через Userscript/Tampermonkey или как custom JS в настройках CRM) без конфликтов стилей (благодаря Shadow DOM) и с максимальной производительностью.

---

## Шаг 4.1: Архитектура и инициализация React-виджета

**Проблема:** Внедрение React в чужой DOM (Битрикс24) часто ломает стили или блокируется CSP.
**Решение:** Использование Web Components (Custom Elements) с Shadow DOM для полной изоляции CSS и инкапсуляции логики.

**1. Инициализация фронтенд-проекта (в отдельной папке `frontend`):**
```bash
mkdir frontend && cd frontend
npm create vite@latest . -- --template react-ts
npm install
npm install react react-dom lucide-react clsx tailwind-merge
npm install -D tailwindcss postcss autoprefixer @types/node
npx tailwindcss init -p
```

**2. Настройка Tailwind CSS (`tailwind.config.js`):**
```javascript
/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        // Цвета, адаптированные под нейтральный вид поверх любой CRM
        copilot: {
          bg: "rgba(255, 255, 255, 0.95)",
          border: "#e2e8f0",
          text: "#0f172a",
          success: "#10b981", // Зеленый (высокая уверенность)
          warning: "#f59e0b", // Желтый (средняя)
          danger: "#ef4444",  // Красный (низкая)
        }
      }
    },
  },
  plugins: [],
}
```

**3. Обертка Web Component (`src/CopilotWidget.tsx`):**
Этот файл позволяет монтировать React-приложение внутрь Shadow DOM.
```tsx
import React, { useEffect, useRef } from 'react';
import ReactDOM from 'react-dom/client';
import App from './App';
import './index.css'; // Tailwind стили

class CopilotWidgetElement extends HTMLElement {
  private root: ShadowRoot;
  private reactRoot: ReactDOM.Root | null = null;

  constructor() {
    super();
    // Создаем Shadow DOM для полной изоляции стилей от Битрикс24
    this.root = this.attachShadow({ mode: 'open' });
    
    // Создаем контейнер для React
    const container = document.createElement('div');
    container.id = 'copilot-react-root';
    this.root.appendChild(container);
  }

  connectedCallback() {
    // Монтируем React при добавлении элемента в DOM
    this.reactRoot = ReactDOM.createRoot(this.root.getElementById('copilot-react-root')!);
    this.reactRoot.render(
      <React.StrictMode>
        <App />
      </React.StrictMode>
    );
  }

  disconnectedCallback() {
    // Очищаем при удалении (предотвращает утечки памяти)
    if (this.reactRoot) {
      this.reactRoot.unmount();
    }
  }
}

// Регистрируем кастомный элемент
if (!customElements.get('ai-copilot-widget')) {
  customElements.define('ai-copilot-widget', CopilotWidgetElement);
}

export default CopilotWidgetElement;
```

---

## Шаг 4.2: Реализация устойчивого WebSocket-клиента

**Проблема:** Соединение может разорваться из-за нестабильной сети. Виджет не должен "умирать", он должен переподключаться, сохраняя контекст звонка.
**Решение:** Кастомный хук с экспоненциальной задержкой (Exponential Backoff).

**Файл: `src/hooks/useCopilotWebSocket.ts`**
```typescript
import { useState, useEffect, useRef, useCallback } from 'react';

// Типы должны строго соответствовать Pydantic-моделям из Этапа 1 и 3
export interface SuggestionPayload {
  suggestion_id: string;
  text: string;
  sources: { title: string; score: number }[];
  confidence: number;
  quick_actions: string[];
}

export interface FeedbackPayload {
  suggestion_id: string;
  rating: 1 | 0 | -1; // 1 = 👍, 0 = нейтрально, -1 = 👎
  corrected_text?: string;
  action_taken?: 'copied' | 'spoken' | 'ignored' | 'edited';
}

export function useCopilotWebSocket(callId: string, operatorId: string) {
  const [suggestion, setSuggestion] = useState<SuggestionPayload | null>(null);
  const [isConnected, setIsConnected] = useState(false);
  const wsRef = useRef<WebSocket | null>(null);
  const reconnectTimeoutRef = useRef<NodeJS.Timeout | null>(null);
  const reconnectAttempts = useRef(0);

  const connect = useCallback(() => {
    // Формируем URL (в продакшене использовать wss://)
    const token = "valid_test_token"; // В реальности брать из контекста Битрикс24
    const wsUrl = `ws://localhost:8000/ws/copilot?operator_id=${operatorId}&call_id=${callId}&auth_token=${token}`;
    
    const ws = new WebSocket(wsUrl);
    wsRef.current = ws;

    ws.onopen = () => {
      console.log('[Copilot] WebSocket connected');
      setIsConnected(true);
      reconnectAttempts.current = 0; // Сброс счетчика при успехе
    };

    ws.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        if (data.type === 'suggestion') {
          setSuggestion(data.payload as SuggestionPayload);
        }
      } catch (e) {
        console.error('[Copilot] Failed to parse WS message', e);
      }
    };

    ws.onclose = () => {
      console.log('[Copilot] WebSocket closed');
      setIsConnected(false);
      setSuggestion(null); // Очищаем подсказку при разрыве связи
      
      // Экспоненциальный backoff: 1с, 2с, 4с, 8с... (макс 30с)
      const delay = Math.min(1000 * Math.pow(2, reconnectAttempts.current), 30000);
      reconnectAttempts.current += 1;
      
      reconnectTimeoutRef.current = setTimeout(() => {
        console.log(`[Copilot] Reconnecting in ${delay}ms...`);
        connect();
      }, delay);
    };

    ws.onerror = (error) => {
      console.error('[Copilot] WebSocket error', error);
      ws.close(); // Триггерит onclose и логику переподключения
    };
  }, [callId, operatorId]);

  useEffect(() => {
    connect();
    return () => {
      if (reconnectTimeoutRef.current) clearTimeout(reconnectTimeoutRef.current);
      if (wsRef.current) wsRef.current.close();
    };
  }, [connect]);

  // Функция отправки фидбека
  const sendFeedback = useCallback((feedback: FeedbackPayload) => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: 'feedback', payload: feedback }));
    }
  }, []);

  return { suggestion, isConnected, sendFeedback };
}
```

---

## Шаг 4.3 и 4.4: Визуализация подсказок и Индикация уверенности

Оператор не должен "читать". Он должен "сканировать". Информация подается иерархически.

**Файл: `src/components/SuggestionCard.tsx`**
```tsx
import React, { useState } from 'react';
import { SuggestionPayload, FeedbackPayload } from '../hooks/useCopilotWebSocket';
import { ThumbsUp, ThumbsDown, Edit3, Copy, MessageSquare, AlertTriangle, CheckCircle, XCircle } from 'lucide-react';
import { clsx } from 'clsx';

interface SuggestionCardProps {
  data: SuggestionPayload;
  onFeedback: (feedback: FeedbackPayload) => void;
  onAction: (action: string) => void;
}

export const SuggestionCard: React.FC<SuggestionCardProps> = ({ data, onFeedback, onAction }) => {
  const [feedbackGiven, setFeedbackGiven] = useState(false);
  const [showEdit, setShowEdit] = useState(false);
  const [editedText, setEditedText] = useState(data.text);

  // 4.4: Логика цветовой индикации уверенности
  const getConfidenceColor = (score: number) => {
    if (score >= 0.8) return 'border-copilot-success text-copilot-success';
    if (score >= 0.6) return 'border-copilot-warning text-copilot-warning';
    return 'border-copilot-danger text-copilot-danger';
  };

  const getConfidenceIcon = (score: number) => {
    if (score >= 0.8) return <CheckCircle size={16} />;
    if (score >= 0.6) return <AlertTriangle size={16} />;
    return <XCircle size={16} />;
  };

  const handleCopy = () => {
    navigator.clipboard.writeText(editedText);
    onAction('copied');
  };

  const handleFeedback = (rating: 1 | 0 | -1, action?: string) => {
    onFeedback({
      suggestion_id: data.suggestion_id,
      rating,
      corrected_text: rating === -1 && showEdit ? editedText : undefined,
      action_taken: action
    });
    setFeedbackGiven(true);
    setShowEdit(false);
  };

  return (
    <div className={clsx(
      "bg-white rounded-lg shadow-xl border-l-4 p-4 w-80 transition-all duration-300",
      getConfidenceColor(data.confidence)
    )}>
      {/* Заголовок и уверенность */}
      <div className="flex justify-between items-start mb-3">
        <div className="flex-1">
          <h3 className="font-bold text-sm text-gray-800">💡 Подсказка AI</h3>
          {data.sources.length > 0 && (
            <p className="text-xs text-gray-500 mt-1 truncate" title={data.sources[0].title}>
              Источник: {data.sources[0].title}
            </p>
          )}
        </div>
        <div className={clsx("flex items-center gap-1 text-xs font-semibold px-2 py-1 rounded-full bg-gray-50", getConfidenceColor(data.confidence))}>
          {getConfidenceIcon(data.confidence)}
          <span>{Math.round(data.confidence * 100)}%</span>
        </div>
      </div>

      {/* Основной текст подсказки */}
      <div className="mb-4">
        {showEdit ? (
          <textarea
            className="w-full text-sm p-2 border rounded focus:ring-2 focus:ring-blue-500 outline-none resize-none"
            rows={4}
            value={editedText}
            onChange={(e) => setEditedText(e.target.value)}
            placeholder="Исправьте подсказку..."
          />
        ) : (
          <p className="text-sm text-gray-700 whitespace-pre-wrap leading-relaxed">
            {data.text}
          </p>
        )}
      </div>

      {/* Быстрые действия */}
      <div className="flex gap-2 mb-4">
        <button 
          onClick={handleCopy}
          className="flex-1 flex items-center justify-center gap-1 bg-gray-100 hover:bg-gray-200 text-gray-700 text-xs font-medium py-2 px-3 rounded transition-colors"
        >
          <Copy size={14} /> Копировать
        </button>
        <button 
          onClick={() => onAction('spoken')}
          className="flex-1 flex items-center justify-center gap-1 bg-blue-50 hover:bg-blue-100 text-blue-700 text-xs font-medium py-2 px-3 rounded transition-colors"
        >
          <MessageSquare size={14} /> Озвучить
        </button>
      </div>

      {/* 4.5: Feedback UI */}
      <div className="border-t pt-3 flex justify-between items-center">
        <span className="text-xs text-gray-400">Насколько это было полезно?</span>
        <div className="flex gap-2">
          {!feedbackGiven ? (
            <>
              <button onClick={() => handleFeedback(1, 'helpful')} className="p-1.5 rounded hover:bg-green-100 text-gray-500 hover:text-green-600 transition-colors" title="Полезно">
                <ThumbsUp size={18} />
              </button>
              <button onClick={() => { setShowEdit(true); handleFeedback(-1, 'edited'); }} className="p-1.5 rounded hover:bg-yellow-100 text-gray-500 hover:text-yellow-600 transition-colors" title="Исправить">
                <Edit3 size={18} />
              </button>
              <button onClick={() => handleFeedback(-1, 'not_helpful')} className="p-1.5 rounded hover:bg-red-100 text-gray-500 hover:text-red-600 transition-colors" title="Бесполезно">
                <ThumbsDown size={18} />
              </button>
            </>
          ) : (
            <span className="text-xs text-green-600 font-medium flex items-center gap-1">
              <CheckCircle size={14} /> Спасибо за оценку!
            </span>
          )}
        </div>
      </div>
    </div>
  );
};
```

---

## Шаг 4.6: Адаптация, Drag-and-Drop и Главный компонент

Виджет должен быть перемещаемым, чтобы не перекрывать важные поля в Битрикс24, и адаптироваться под тему.

**Файл: `src/App.tsx`**
```tsx
import React, { useState, useRef } from 'react';
import { useCopilotWebSocket, FeedbackPayload } from './hooks/useCopilotWebSocket';
import { SuggestionCard } from './components/SuggestionCard';
import { GripVertical, Minimize2, Maximize2 } from 'lucide-react';

// Моковые данные для демонстрации (в реальности приходят из callId)
const CALL_ID = "test_call_123";
const OPERATOR_ID = "op_999";

export default function App() {
  const { suggestion, isConnected, sendFeedback } = useCopilotWebSocket(CALL_ID, OPERATOR_ID);
  
  // Состояние для Drag-and-Drop
  const [position, setPosition] = useState({ x: 20, y: 100 });
  const [isMinimized, setIsMinimized] = useState(false);
  const widgetRef = useRef<HTMLDivElement>(null);
  const dragStartPos = useRef({ x: 0, y: 0 });
  const widgetStartPos = useRef({ x: 0, y: 0 });
  const isDragging = useRef(false);

  // Логика перетаскивания
  const handleMouseDown = (e: React.MouseEvent) => {
    if ((e.target as HTMLElement).closest('button')) return; // Игнорируем клики по кнопкам
    isDragging.current = true;
    dragStartPos.current = { x: e.clientX, y: e.clientY };
    widgetStartPos.current = { ...position };
    document.addEventListener('mousemove', handleMouseMove);
    document.addEventListener('mouseup', handleMouseUp);
  };

  const handleMouseMove = (e: MouseEvent) => {
    if (!isDragging.current) return;
    const dx = e.clientX - dragStartPos.current.x;
    const dy = e.clientY - dragStartPos.current.y;
    setPosition({
      x: Math.max(0, widgetStartPos.current.x + dx),
      y: Math.max(0, widgetStartPos.current.y + dy)
    });
  };

  const handleMouseUp = () => {
    isDragging.current = false;
    document.removeEventListener('mousemove', handleMouseMove);
    document.removeEventListener('mouseup', handleMouseUp);
  };

  const handleAction = (action: string) => {
    console.log(`Action triggered: ${action}`);
    // Здесь можно интегрировать с Битрикс24 через postMessage или BX24.callMethod
  };

  return (
    <div 
      ref={widgetRef}
      className="fixed z-[9999] transition-shadow duration-200"
      style={{ 
        left: position.x, 
        top: position.y,
        cursor: isDragging.current ? 'grabbing' : 'default'
      }}
    >
      {/* Заголовок виджета (Drag Handle) */}
      <div 
        onMouseDown={handleMouseDown}
        className="bg-gray-800 text-white px-3 py-2 rounded-t-lg flex items-center justify-between select-none cursor-grab active:cursor-grabbing"
      >
        <div className="flex items-center gap-2">
          <GripVertical size={16} className="text-gray-400" />
          <span className="text-xs font-semibold tracking-wide">AI COPILOT</span>
          <span className={`w-2 h-2 rounded-full ${isConnected ? 'bg-green-400' : 'bg-red-400 animate-pulse'}`}></span>
        </div>
        <button onClick={() => setIsMinimized(!isMinimized)} className="hover:bg-gray-700 p-1 rounded">
          {isMinimized ? <Maximize2 size={14} /> : <Minimize2 size={14} />}
        </button>
      </div>

      {/* Тело виджета */}
      {!isMinimized && (
        <div className="bg-copilot-bg backdrop-blur-sm rounded-b-lg shadow-2xl border border-copilot-border p-1">
          {isConnected ? (
            suggestion ? (
              <SuggestionCard 
                data={suggestion} 
                onFeedback={sendFeedback} 
                onAction={handleAction}
              />
            ) : (
              <div className="p-4 text-center text-gray-400 text-sm w-80">
                <p>🎙️ Слушаю диалог...</p>
                <p className="text-xs mt-1">Подсказки появятся автоматически</p>
              </div>
            )
          ) : (
            <div className="p-4 text-center text-red-500 text-sm w-80">
              <p>⚠️ Нет связи с сервером</p>
              <p className="text-xs mt-1">Попытка переподключения...</p>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
```

---

## Шаг 4.7: Сборка и Интеграция с Битрикс24

**1. Настройка Vite для сборки в один файл (для удобства инъекции):**
Обновите `vite.config.ts`:
```typescript
import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  build: {
    outDir: 'dist',
    rollupOptions: {
      output: {
        entryFileNames: `copilot-widget.js`,
        chunkFileNames: `copilot-widget.js`,
        assetFileNames: `copilot-widget.[ext]`,
      },
    },
  },
});
```
Выполните: `npm run build`. На выходе вы получите `dist/copilot-widget.js`.

**2. Скрипт внедрения (Userscript для Tampermonkey / Custom JS в Битрикс24):**
Этот скрипт динамически загружает наш виджет на страницу CRM.

```javascript
// ==UserScript==
// @name         AI Copilot Widget Injector
// @match        https://*.bitrix24.ru/*
// @grant        none
// ==/UserScript==

(function() {
    'use strict';

    // 1. Создаем элемент виджета
    const widget = document.createElement('ai-copilot-widget');
    widget.style.position = 'fixed';
    widget.style.zIndex = '999999';
    document.body.appendChild(widget);

    // 2. Динамически подгружаем JS бандл (замените URL на ваш реальный хостинг или локальный сервер)
    const script = document.createElement('script');
    script.src = 'http://localhost:5173/src/CopilotWidget.tsx'; // В продакшене: https://your-cdn.com/copilot-widget.js
    script.type = 'module';
    document.head.appendChild(script);

    console.log('[Injector] AI Copilot Widget injected successfully');
})();
```
*(Примечание: Для локальной разработки с Vite нужно использовать плагин `vite-plugin-singlefile` или настроить CORS, чтобы Битрикс мог загрузить скрипт с localhost).*

---

## Шаг 4.8: Двусторонняя связь с Битрикс24 (Бонус для Production)

Чтобы кнопка "Вставить в чат" работала реально, виджет должен общаться с API Битрикс24. Поскольку виджет изолирован, мы используем `window.postMessage` или прямой вызов, если скрипт внедрен в основной контекст.

**Добавьте в `src/App.tsx` функцию `handleAction`:**
```typescript
  const handleAction = (action: string) => {
    if (action === 'copied') {
      navigator.clipboard.writeText(editedText);
    } else if (action === 'insert_to_chat') {
      // Эвристика для поиска поля ввода чата в Битрикс24 (селекторы могут меняться, это пример)
      const chatInput = document.querySelector('.report-telephony-chat-textarea') as HTMLTextAreaElement;
      if (chatInput) {
        chatInput.value = editedText;
        chatInput.focus();
        // Эмуляция ввода для триггера React-событий Битрикс24
        chatInput.dispatchEvent(new Event('input', { bubbles: true }));
      } else {
        console.warn('Chat input not found in DOM');
      }
    }
  };
```

---

## Что мы достигли в Этапе 4:

1. ✅ **Полная изоляция (Shadow DOM):** Виджет не ломает стили Битрикс24 и не ломается сам, даже если 1С-Битрикс обновит свою верстку.
2. ✅ **Устойчивость связи (Exponential Backoff):** WebSocket автоматически переподключается при обрывах, не требуя перезагрузки страницы оператором.
3. ✅ **Когнитивная эргономика:** Цветовая индикация уверенности (Зеленый/Желтый/Красный) и иерархическая верстка позволяют оператору оценить достоверность подсказки за доли секунды.
4. ✅ **Бесшовный Feedback Loop:** Кнопки 👍/👎/✏️ встроены прямо в карточку. Исправленный текст (`corrected_text`) отправляется на бэкенд, создавая бесценный датасет для дообучения Reranker на Этапе 5.
5. ✅ **UX-адаптивность:** Drag-and-drop позволяет оператору убрать виджет, если он мешает, но оставить его под рукой.

