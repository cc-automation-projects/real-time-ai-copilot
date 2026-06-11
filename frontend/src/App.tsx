import React, { useState, useRef } from 'react';
import { useCopilotWebSocket, FeedbackPayload } from './hooks/useCopilotWebSocket';
import { SuggestionCard } from './components/SuggestionCard';
import { GripVertical, Minimize2, Maximize2 } from 'lucide-react';

const CALL_ID = "test_call_123";
const OPERATOR_ID = "op_999";

export default function App() {
  const { suggestion, isConnected, sendFeedback } = useCopilotWebSocket(CALL_ID, OPERATOR_ID);

  const [position, setPosition] = useState({ x: 20, y: 100 });
  const [isMinimized, setIsMinimized] = useState(false);
  const widgetRef = useRef<HTMLDivElement>(null);
  const dragStartPos = useRef({ x: 0, y: 0 });
  const widgetStartPos = useRef({ x: 0, y: 0 });
  const isDragging = useRef(false);

  const handleMouseDown = (e: React.MouseEvent) => {
    if ((e.target as HTMLElement).closest('button')) return;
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
                <p>Слушаю диалог...</p>
                <p className="text-xs mt-1">Подсказки появятся автоматически</p>
              </div>
            )
          ) : (
            <div className="p-4 text-center text-red-500 text-sm w-80">
              <p>Нет связи с сервером</p>
              <p className="text-xs mt-1">Попытка переподключения...</p>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
