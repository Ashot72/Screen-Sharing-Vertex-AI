// Web server for Real-time Multimodal Interaction using Vertex AI Multimodal Live API
import dotenv from 'dotenv';
import express, { Request, Response } from 'express';
import cors from 'cors';
import path from 'path';
import fs from 'fs';
import { GoogleAuth } from 'google-auth-library';
import { GoogleGenAI, Modality } from '@google/genai';
import { WebSocketServer, WebSocket } from 'ws';
import { createServer } from 'http';

// Load environment variables
dotenv.config();

// ============================================================================
// Constants
// ============================================================================

const CONFIG = {
    PROJECT_ID: process.env.PROJECT_ID,
    LOCATION: process.env.LOCATION || 'us-central1',
    PORT: Number(process.env.PORT) || 3000,
    LIVE_MODEL: 'gemini-live-2.5-flash-native-audio',
    // Test mode: Set to 'video-only' to skip audio processing and test video-only input
    // Options: 'multimodal' | 'video-only' | 'audio-only'
    TEST_MODE: process.env.TEST_MODE || 'multimodal',
} as const;

const PATHS = {
    SERVICE_ACCOUNT_KEY: path.resolve(process.cwd(), 'service-account-key.json'),
} as const;

// ============================================================================
// Services
// ============================================================================

class AuthenticationService {
    static async getAccessToken(): Promise<string> {
        const auth = new GoogleAuth({
            keyFilename: PATHS.SERVICE_ACCOUNT_KEY,
            scopes: ['https://www.googleapis.com/auth/cloud-platform'],
        });
        const client = await auth.getClient();
        const accessToken = await client.getAccessToken();

        if (!accessToken.token) {
            throw new Error('Failed to obtain access token');
        }

        return accessToken.token;
    }

    static async validateCredentials(): Promise<void> {
        try {
            await this.getAccessToken();
        } catch (error) {
            throw new Error(
                `Failed to validate service account credentials: ${error instanceof Error ? error.message : String(error)}`
            );
        }
    }
}

// ============================================================================
// Utilities
// ============================================================================

class DataValidationUtils {
    private static readonly BASE64_REGEX = /^[A-Za-z0-9+/]*={0,2}$/;

    /**
     * Validates and cleans a base64 string
     * @param data - The data to validate and clean (can be string, Buffer, or other)
     * @returns Clean base64 string or null if invalid
     */
    static validateAndCleanBase64(data: unknown): string | null {
        if (!data || (typeof data === 'string' && data.length === 0)) {
            return null;
        }

        let cleanedData: string;

        // Convert to string if needed
        if (typeof data === 'string') {
            cleanedData = data;
        } else if (Buffer.isBuffer(data)) {
            cleanedData = data.toString('base64');
        } else {
            cleanedData = String(data);
        }

        // Remove whitespace
        cleanedData = cleanedData.trim();

        // Validate base64 format
        if (!this.BASE64_REGEX.test(cleanedData)) {
            return null;
        }

        return cleanedData;
    }

    /**
     * Validates that transformed data has the correct structure for Live API
     */
    static validateTransformedData(data: any): boolean {
        return (
            data?.media &&
            typeof data.media.data === 'string' &&
            typeof data.media.mimeType === 'string'
        );
    }
}

class RealtimeInputProcessor {
    /**
     * Processes video input and transforms it for Live API
     */
    static processVideoInput(
        videoData: unknown,
        mimeType: string | undefined,
        clientSession: ClientSession
    ): any | null {
        if (CONFIG.TEST_MODE === 'audio-only') {
            return null;
        }

        const cleanedData = DataValidationUtils.validateAndCleanBase64(videoData);
        if (!cleanedData) {
            return null;
        }

        const finalMimeType = mimeType || 'image/jpeg';
        const transformedData = {
            media: {
                data: cleanedData,
                mimeType: finalMimeType,
            },
        };

        if (!DataValidationUtils.validateTransformedData(transformedData)) {
            return null;
        }

        // Update session state
        clientSession.hasSentMedia = true;
        clientSession.lastMediaFrame = {
            data: cleanedData,
            mimeType: finalMimeType,
        };

        return transformedData;
    }

    /**
     * Processes audio input and transforms it for Live API
     */
    static processAudioInput(
        audioData: unknown,
        mimeType: string | undefined,
        clientSession: ClientSession
    ): any | null {
        if (CONFIG.TEST_MODE === 'video-only') {
            return null;
        }

        // Require media to be sent first for multimodal sessions
        if (!clientSession.hasSentMedia) {
            return null;
        }

        const cleanedData = DataValidationUtils.validateAndCleanBase64(audioData);
        if (!cleanedData) {
            return null;
        }

        const finalMimeType = mimeType || 'audio/pcm;rate=16000';
        const transformedData = {
            media: {
                data: cleanedData,
                mimeType: finalMimeType,
            },
        };

        if (!DataValidationUtils.validateTransformedData(transformedData)) {
            return null;
        }

        return transformedData;
    }

    /**
     * Processes realtime input message and returns transformed data for Live API
     */
    static processRealtimeInput(
        message: any,
        clientSession: ClientSession
    ): any | null {
        if (message.data.video) {
            return this.processVideoInput(
                message.data.video.data,
                message.data.video.mimeType,
                clientSession
            );
        }

        if (message.data.audio) {
            return this.processAudioInput(
                message.data.audio.data,
                message.data.audio.mimeType,
                clientSession
            );
        }

        if (message.data.media) {
            // Already in correct format, but validate it
            if (DataValidationUtils.validateTransformedData(message.data)) {
                return message.data;
            }
        }

        return null;
    }
}

// ============================================================================
// Express App Setup
// ============================================================================

const app = express();
app.use(cors());
app.use(express.json());
app.use(express.static('public'));

// Health check endpoint
app.get('/api/health', (_req: Request, res: Response) => {
    res.json({ status: 'ok', service: 'Vertex AI Live API' });
});

// ============================================================================
// WebSocket Server for Live API
// ============================================================================

const server = createServer(app);
const wss = new WebSocketServer({ server, path: '/ws' });

interface ClientSession {
    ws: WebSocket;
    liveSession: {
        sendRealtimeInput: (data: unknown) => Promise<void>;
        close: () => void;
    };
    isConnected: boolean;
    hasSentMedia: boolean; // Track if we've sent media (video) at least once
    lastMediaFrame: { data: string; mimeType: string } | null; // Store last media frame to include with audio
}

const activeSessions = new Map<string, ClientSession>();

wss.on('connection', (ws: WebSocket, _req: any) => {
    const sessionId = `session-${Date.now()}-${Math.random().toString(36).substr(2, 9)}`;

    let clientSession: ClientSession | null = null;

    ws.on('message', async (data: Buffer) => {
        try {
            const message = JSON.parse(data.toString());

            if (message.type === 'connect') {
                // Initialize Live API connection
                try {
                    // Validate authentication before connecting
                    await AuthenticationService.getAccessToken();

                    // Initialize GoogleGenAI with Vertex AI configuration
                    const ai = new GoogleGenAI({
                        vertexai: true,
                        project: CONFIG.PROJECT_ID,
                        location: CONFIG.LOCATION,
                        httpOptions: { 
                            apiVersion: 'v1beta1', // or 'v1' for stability
                        },
                    });

                    // Create session object first
                    const session: ClientSession = {
                        ws,
                        liveSession: {
                            sendRealtimeInput: async (data: unknown) => {
                                // Will be set after liveSession is created
                            },
                            close: () => {
                                // Will be set after liveSession is created
                            },
                        },
                        isConnected: false,
                        hasSentMedia: false,
                        lastMediaFrame: null,
                    };

                    const liveSession = await ai.live.connect({
                        model: CONFIG.LIVE_MODEL,
                        config: {
                            // Only one response modality can be specified
                            // AUDIO includes both audio output and text transcription
                            responseModalities: [Modality.AUDIO],
                            systemInstruction:
                                message.systemInstruction ||
                                'You are a helpful AI assistant. When you see content on the shared screen, describe it and answer questions about it in a friendly, conversational way.',
                        },
                        callbacks: {
                            onopen: () => {
                                session.isConnected = true;
                                ws.send(JSON.stringify({ type: 'connected' }));
                            },
                            onmessage: (liveMessage: unknown) => {
                                // Forward Live API messages to client
                                try {
                                    // Check for GoAway message (session about to terminate)
                                    if (
                                        liveMessage &&
                                        typeof liveMessage === 'object' &&
                                        'goAway' in liveMessage
                                    ) {
                                        // GoAway message detected - session will terminate soon
                                        // The client will handle this appropriately
                                    }

                                    ws.send(
                                        JSON.stringify({
                                            type: 'live_message',
                                            data: liveMessage,
                                        })
                                    );
                                } catch (err) {
                                    // Error sending message to client - connection may be closed
                                    const errorMessage = err instanceof Error ? err.message : String(err);
                                    // Try to notify client of the error
                                    try {
                                        ws.send(
                                            JSON.stringify({
                                                type: 'error',
                                                message: `Failed to forward Live API message: ${errorMessage}`,
                                            })
                                        );
                                    } catch {
                                        // WebSocket is closed, cannot send error message
                                    }
                                }
                            },
                            onerror: (error: Error | unknown) => {
                                const errorMessage =
                                    error instanceof Error ? error.message : String(error);
                                ws.send(
                                    JSON.stringify({
                                        type: 'error',
                                        message: errorMessage,
                                    })
                                );
                            },
                            onclose: (event: { reason?: string; code?: number } | unknown) => {
                                const reason =
                                    event && typeof event === 'object' && 'reason' in event
                                        ? String(event.reason)
                                        : 'Connection closed';
                                const code =
                                    event && typeof event === 'object' && 'code' in event
                                        ? event.code
                                        : undefined;
                                
                                if (clientSession) {
                                    clientSession.isConnected = false;
                                }
                                ws.send(
                                    JSON.stringify({
                                        type: 'closed',
                                        reason: reason,
                                        code: code,
                                    })
                                );
                            },
                        },
                    });

                    // Update session with liveSession methods
                    session.liveSession = {
                        sendRealtimeInput: async (data: unknown) => {
                            try {
                                await liveSession.sendRealtimeInput(data as any);
                            } catch (wrapperError) {
                                throw wrapperError;
                            }
                        },
                        close: () => {
                            liveSession.close();
                        },
                    };

                    clientSession = session;
                    activeSessions.set(sessionId, session);
                } catch (error) {
                    ws.send(
                        JSON.stringify({
                            type: 'error',
                            message:
                                error instanceof Error
                                    ? error.message
                                    : 'Failed to connect to Live API',
                        })
                    );
                }
            } else if (message.type === 'realtime_input') {
                // Forward realtime input to Live API
                if (!clientSession || !clientSession.isConnected) {
                    ws.send(
                        JSON.stringify({
                            type: 'error',
                            message: 'Live API not connected',
                        })
                    );
                    return;
                }

                try {
                    const transformedData = RealtimeInputProcessor.processRealtimeInput(
                        message,
                        clientSession
                    );

                    if (!transformedData) {
                        // Invalid or skipped data (e.g., test mode, validation failed)
                        return;
                    }

                    await clientSession.liveSession.sendRealtimeInput(transformedData);
                } catch (error) {
                    const errorMessage = error instanceof Error ? error.message : String(error);
                    ws.send(
                        JSON.stringify({
                            type: 'error',
                            message: errorMessage,
                        })
                    );
                }
            }
        } catch (error) {
            ws.send(
                JSON.stringify({
                    type: 'error',
                    message: error instanceof Error ? error.message : 'Failed to process message',
                })
            );
        }
    });

    ws.on('close', (code: number, reason: Buffer) => {
        if (clientSession) {
            if (clientSession.liveSession) {
                try {
                    clientSession.liveSession.close();
                } catch (error) {
                    // Error closing Live API session - session may already be closed
                    // This is not critical, so we continue with cleanup
                }
            }
            activeSessions.delete(sessionId);
        }
    });

    ws.on('error', (error) => {
        // WebSocket error - connection issues are handled by onclose
        // Logging can be added here if needed for debugging
    });

    // Send initial connection message
    ws.send(
        JSON.stringify({
            type: 'ready',
            sessionId,
        })
    );
});

// ============================================================================
// Server Startup
// ============================================================================

async function validateConfig(): Promise<void> {
    if (!CONFIG.PROJECT_ID) {
        throw new Error('PROJECT_ID or GOOGLE_CLOUD_PROJECT must be set in environment variables');
    }

    // Ensure service account key file exists
    if (!fs.existsSync(PATHS.SERVICE_ACCOUNT_KEY)) {
        throw new Error(
            `Service account key file not found at: ${PATHS.SERVICE_ACCOUNT_KEY}\n` +
                'Please place your service-account-key.json file in the project root directory.'
        );
    }

    // Set environment variables as per official documentation
    // These are used by @google/genai SDK for Vertex AI authentication
    process.env.GOOGLE_CLOUD_PROJECT = CONFIG.PROJECT_ID;
    process.env.GOOGLE_CLOUD_LOCATION = CONFIG.LOCATION;
    process.env.GOOGLE_GENAI_USE_VERTEXAI = 'true';
    process.env.GOOGLE_APPLICATION_CREDENTIALS = PATHS.SERVICE_ACCOUNT_KEY;

    // Validate credentials by attempting to get an access token
    await AuthenticationService.validateCredentials();
}

// Initialize configuration and start server
validateConfig()
    .then(() => {
        server.listen(CONFIG.PORT, () => {
            // Server started
        });
    })
    .catch((error) => {
        process.exit(1);
});
