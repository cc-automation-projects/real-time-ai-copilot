import asyncio
import json
import uuid

from fastapi import APIRouter, Query, WebSocket, WebSocketDisconnect

from app.core.context import clear_session_context, set_session_context
from app.core.exceptions import BitrixError
from app.core.logger import logger
from app.core.metrics import (
    ACTIVE_WEBSOCKET_CONNECTIONS,
    AUDIO_CHUNKS_RECEIVED_TOTAL,
    WEBSOCKET_CONNECTIONS_TOTAL,
)
from app.integrations.asr.yandex_speechkit import asr_client
from app.integrations.crm.bitrix24 import bitrix_client
from app.models.nlu import IntentType
from app.models.session import CallMetadata, DialogTurn
from app.services.audio_buffer import audio_buffer_registry
from app.services.diarization import diarization_service
from app.services.feature_flags import feature_flags
from app.services.hybrid_search import hybrid_search_service
from app.services.intent_classifier import intent_classifier
from app.services.ner import ner_service
from app.services.session import session_manager
from app.services.vad import vad_processor

router = APIRouter()

@router.websocket("/ws/copilot")
async def copilot_websocket_endpoint(
    websocket: WebSocket,
    operator_id: str = Query(..., description="ID оператора"),
    call_id: str = Query(..., description="Уникальный ID звонка из АТС"),
    auth_token: str = Query(..., description="Токен авторизации"),
    client_phone: str = Query(None, description="Номер клиента")
):
    if not auth_token.startswith("valid_"):
        await websocket.close(code=4001, reason="Invalid auth token")
        return

    buffer = await audio_buffer_registry.get_or_create(call_id)

    session = await session_manager.get_session(call_id)

    if not session:
        logger.info("session_not_found_creating_new", call_id=call_id)
        call_metadata = CallMetadata(
            call_id=call_id,
            client_phone=client_phone
        )
        session = await session_manager.create_session(
            operator_id=operator_id,
            call_metadata=call_metadata
        )
    else:
        session.operator_id = operator_id
        await session_manager.update_session(session)

    set_session_context(session_id=session.session_id, operator_id=operator_id, call_id=call_id)
    logger.info("websocket_connection_attempt")

    vad_processor.reset()

    asr_audio_queue = asyncio.Queue()
    asr_task = None

    async def asr_streaming_task():
        async def audio_generator():
            while True:
                chunk = await asr_audio_queue.get()
                if chunk is None:
                    break
                yield chunk

        try:
            async for result in asr_client.stream_recognition(session_id=call_id, audio_chunks_generator=audio_generator()):
                if result["final"]:
                    recognized_text = result["text"].strip()

                    if not recognized_text:
                        continue

                    logger.info("asr_final_transcript", session_id=call_id, text=recognized_text)

                    is_first_turn = (session.total_turns == 0)
                    speaker_role = diarization_service.identify_speaker(
                        session=session,
                        recognized_text=recognized_text,
                        is_first_turn=is_first_turn
                    )

                    ner_task = asyncio.create_task(ner_service.extract(recognized_text))
                    intent_task = asyncio.create_task(intent_classifier.classify(recognized_text))

                    turn = DialogTurn(
                        sequence_number=session.total_turns + 1,
                        role=speaker_role,
                        text=recognized_text,
                        confidence=result["confidence"]
                    )
                    session.add_turn(turn)

                    logger.info(
                        "dialog_turn_saved",
                        session_id=call_id,
                        role=speaker_role.value,
                        turn_number=session.total_turns
                    )

                    nlu_result, (intent, intent_conf) = await asyncio.gather(ner_task, intent_task)

                    session.dialog_turns[-1].entities = {
                        e.entity_type: e.value for e in nlu_result.entities
                    }
                    session.dialog_turns[-1].intent = intent.value

                    logger.info(
                        "nlu_completed",
                        session_id=call_id,
                        intent=intent.value,
                        intent_conf=round(intent_conf, 2),
                        entities_count=len(nlu_result.entities)
                    )

                    await session_manager.update_session(session)

                    if speaker_role.value == "client" and intent not in [IntentType.GREETING, IntentType.OTHER]:

                        _text, _nlu = recognized_text, nlu_result

                        async def trigger_rag(text=_text, nlu=_nlu):
                            logger.info("triggering_full_rag_pipeline", session_id=call_id)

                            show_ui = await feature_flags.is_enabled(
                                "copilot_suggestions_ui",
                                operator_id=session.operator_id,
                                queue_name=session.call_metadata.queue_name if session.call_metadata else None
                            )

                            rag_result = await hybrid_search_service.search_and_summarize(
                                session=session,
                                text=text,
                                nlu_result=nlu
                            )

                            if show_ui and rag_result["status"] == "success":
                                suggestion_id = str(uuid.uuid4())
                                session.add_suggestion_id(suggestion_id)
                                await session_manager.update_session(session)

                                suggestion_msg = {
                                    "type": "suggestion",
                                    "suggestion_id": suggestion_id,
                                    "text": rag_result["suggestion_text"],
                                    "sources": rag_result["sources"],
                                    "confidence": rag_result["confidence"],
                                    "quick_actions": ["copy", "speak"]
                                }
                                await websocket.send_json(suggestion_msg)

                                logger.info(
                                    "rag_suggestion_sent",
                                    session_id=call_id,
                                    suggestion_id=suggestion_id,
                                    suggestion_preview=rag_result["suggestion_text"][:50]
                                )
                            elif not show_ui:
                                logger.debug("suggestion_suppressed_by_feature_flag", operator_id=session.operator_id)

                        asyncio.create_task(trigger_rag())  # noqa: RUF006
        except Exception as e:
            logger.error("asr_streaming_task_error", session_id=call_id, error=str(e))

    try:
        await websocket.accept()
        ACTIVE_WEBSOCKET_CONNECTIONS.inc()
        WEBSOCKET_CONNECTIONS_TOTAL.inc()
        logger.info("websocket_connection_accepted")

        async def fetch_crm_context():
            if session.call_metadata and session.call_metadata.client_phone:
                try:
                    context = await bitrix_client.get_context_by_phone(session.call_metadata.client_phone)
                    if context:
                        session.bitrix_context = context
                        await session_manager.update_session(session)
                        logger.info("crm_context_attached_to_session", session_id=call_id)
                except BitrixError:
                    logger.warning("crm_context_fetch_failed_fallback_mode", session_id=call_id)
                except Exception as e:
                    logger.error("crm_context_unexpected_error", session_id=call_id, error=str(e))

        asyncio.create_task(fetch_crm_context())  # noqa: RUF006

        asr_task = asyncio.create_task(asr_streaming_task())

        while True:
            message = await websocket.receive()

            if "bytes" in message:
                data = message["bytes"]
                if not data:
                    continue

                duration_ms = (len(data) / 32000) * 1000

                await buffer.append(data=data, duration_ms=duration_ms)
                AUDIO_CHUNKS_RECEIVED_TOTAL.labels(operator_id=operator_id).inc()

                vad_result = vad_processor.process_chunk(data)

                if vad_result:
                    if 'start' in vad_result:
                        logger.debug("vad_speech_started", session_id=call_id)
                    elif 'end' in vad_result:
                        logger.debug("vad_speech_ended", session_id=call_id)

                await asr_audio_queue.put(data)

            elif "text" in message:
                try:
                    control_msg = json.loads(message["text"])
                    msg_type = control_msg.get("type")

                    if msg_type == "feedback":
                        payload = control_msg.get("payload", {})
                        suggestion_id = payload.get("suggestion_id")
                        rating = payload.get("rating")
                        corrected_text = payload.get("corrected_text")
                        action_taken = payload.get("action_taken")

                        logger.info(
                            "feedback_received",
                            session_id=call_id,
                            suggestion_id=suggestion_id,
                            rating=rating,
                            action_taken=action_taken,
                            has_correction=bool(corrected_text)
                        )

                        await session_manager.record_feedback(
                            session_id=session.session_id,
                            suggestion_id=suggestion_id,
                            rating=rating,
                            corrected_text=corrected_text,
                            action_taken=action_taken
                        )

                    else:
                        logger.debug("unknown_control_message", type=msg_type)

                except json.JSONDecodeError:
                    logger.warning("invalid_json_from_client")

    except WebSocketDisconnect:
        logger.info("websocket_disconnected_by_client")
    except Exception as e:
        logger.error("websocket_unexpected_error", error=str(e), exc_info=True)
    finally:
        logger.info("websocket_connection_cleanup_start")

        if asr_task and not asr_task.done():
            await asr_audio_queue.put(None)
            try:
                await asyncio.wait_for(asr_task, timeout=2.0)
            except TimeoutError:
                asr_task.cancel()
                logger.warning("asr_task_timeout_on_cleanup")

        await audio_buffer_registry.remove(call_id)
        session.is_active = False
        await session_manager.update_session(session)
        clear_session_context()
        ACTIVE_WEBSOCKET_CONNECTIONS.dec()
        logger.info("websocket_connection_cleanup_complete")
