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
      action_taken: action as FeedbackPayload['action_taken']
    });
    setFeedbackGiven(true);
    setShowEdit(false);
  };

  return (
    <div className={clsx(
      "bg-white rounded-lg shadow-xl border-l-4 p-4 w-80 transition-all duration-300",
      getConfidenceColor(data.confidence)
    )}>
      <div className="flex justify-between items-start mb-3">
        <div className="flex-1">
          <h3 className="font-bold text-sm text-gray-800">Подсказка AI</h3>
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
