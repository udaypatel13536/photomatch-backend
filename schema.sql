-- Run this in Supabase SQL Editor (Settings → SQL Editor)

-- Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- Events table
CREATE TABLE events (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name VARCHAR(255) NOT NULL,
    description TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Photos table
CREATE TABLE photos (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    event_id UUID NOT NULL REFERENCES events(id) ON DELETE CASCADE,
    original_filename VARCHAR(500) NOT NULL,
    storage_path VARCHAR(500) NOT NULL,
    mime_type VARCHAR(100) DEFAULT 'image/jpeg',
    file_size BIGINT,
    face_count INT DEFAULT 0,
    processed BOOLEAN DEFAULT FALSE,
    uploaded_at TIMESTAMPTZ DEFAULT NOW()
);

-- Face embeddings — 128-dim for SFace model (fits Render free tier)
-- If you switch to FaceNet512, use vector(512) instead
CREATE TABLE face_embeddings (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    photo_id UUID NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    embedding vector(128),
    facial_area JSONB,
    confidence FLOAT,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Vector similarity search index
CREATE INDEX idx_face_embeddings_vector
    ON face_embeddings
    USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 100);

CREATE INDEX idx_face_embeddings_photo ON face_embeddings(photo_id);
CREATE INDEX idx_photos_event ON photos(event_id);
