import { useState, useEffect, useRef, useCallback } from 'react';

export interface SuggestionPayload {
  suggestion_id: string;
  text: string;
  sources: { title: string; score: number }[];
  confidence: number;
  quick_actions: string[];
}

export interface FeedbackPayload {
  suggestion_id: string;
  rating: 1 | 0 | -1;
  corrected_text?: string;
  action_taken?: 'copied' | 'spoken' | 'ignored' | 'edited';
}

export function useCopilotWebSocket(callId: string, operatorId: string) {
  const [suggestion, setSuggestion] = useState<SuggestionPayload | null>(null);
  const [isConnected, setIsConnected] = useState(false);
  const wsRef = useRef<WebSocket | null>(null);
  const reconnectTimeoutRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const reconnectAttempts = useRef(0);

  const connect = useCallback(() => {
    const token = "valid_test_token";
    const wsUrl = `ws://localhost:8000/ws/copilot?operator_id=${operatorId}&call_id=${callId}&auth_token=${token}`;

    const ws = new WebSocket(wsUrl);
    ws.binaryType = 'arraybuffer';
    wsRef.current = ws;

    ws.onopen = () => {
      console.log('[Copilot] WebSocket connected');
      setIsConnected(true);
      reconnectAttempts.current = 0;
    };

    ws.onmessage = (event) => {
      try {
        if (typeof event.data === 'string') {
          const data = JSON.parse(event.data);
          if (data.type === 'suggestion') {
            setSuggestion(data as SuggestionPayload);
          }
        }
      } catch (e) {
        console.error('[Copilot] Failed to parse WS message', e);
      }
    };

    ws.onclose = () => {
      console.log('[Copilot] WebSocket closed');
      setIsConnected(false);
      setSuggestion(null);

      const delay = Math.min(1000 * Math.pow(2, reconnectAttempts.current), 30000);
      reconnectAttempts.current += 1;

      reconnectTimeoutRef.current = setTimeout(() => {
        console.log(`[Copilot] Reconnecting in ${delay}ms...`);
        connect();
      }, delay);
    };

    ws.onerror = () => {
      ws.close();
    };
  }, [callId, operatorId]);

  useEffect(() => {
    connect();
    return () => {
      if (reconnectTimeoutRef.current) clearTimeout(reconnectTimeoutRef.current);
      if (wsRef.current) wsRef.current.close();
    };
  }, [connect]);

  const sendFeedback = useCallback((feedback: FeedbackPayload) => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: 'feedback', payload: feedback }));
    }
  }, []);

  return { suggestion, isConnected, sendFeedback };
}
