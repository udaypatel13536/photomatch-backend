require("express-async-errors");
require("dotenv").config();

const express = require("express");
const cors = require("cors");
const multer = require("multer");
const { Pool } = require("pg");
const { createClient } = require("@supabase/supabase-js");
const axios = require("axios");
const FormData = require("form-data");
const crypto = require("crypto");
const fs = require("fs");
const os = require("os");
const path = require("path");

const app = express();
app.use(cors());
app.use(express.json());

// ── Database (Supabase PostgreSQL via connection string) ──
const pool = new Pool({
  connectionString: process.env.DATABASE_URL,
  ssl: { rejectUnauthorized: false },
});

// ── Supabase client (for Storage) ──
const supabase = createClient(
  process.env.SUPABASE_URL,
  process.env.SUPABASE_SERVICE_KEY
);

const STORAGE_BUCKET = "photos";
const AI_URL = process.env.AI_SERVICE_URL;

// ── Multer (disk storage to avoid RAM limits) ──
const upload = multer({
  storage: multer.diskStorage({
    destination: os.tmpdir(),
    filename: (req, file, cb) => cb(null, `${crypto.randomUUID()}${path.extname(file.originalname)}`),
  }),
  limits: { fileSize: 50 * 1024 * 1024 },
  fileFilter: (req, file, cb) => {
    if (file.mimetype.startsWith("image/")) cb(null, true);
    else cb(new Error("Only image files allowed"), false);
  },
});

// ══════════════════════════════════════
// ROUTES
// ══════════════════════════════════════

// ── Health check ──
app.get("/api/health", (req, res) => {
  res.json({ status: "ok", service: "photomatch-api" });
});

// ── Create event ──
app.post("/api/events", async (req, res) => {
  const { name, description } = req.body;
  if (!name) return res.status(400).json({ error: "Event name is required" });

  const result = await pool.query(
    "INSERT INTO events (name, description) VALUES ($1, $2) RETURNING *",
    [name, description || ""]
  );
  res.status(201).json({ event: result.rows[0] });
});

// ── List events ──
app.get("/api/events", async (req, res) => {
  const result = await pool.query(`
    SELECT e.*,
      (SELECT COUNT(*) FROM photos WHERE event_id = e.id) AS photo_count
    FROM events e ORDER BY created_at DESC
  `);
  res.json({ events: result.rows });
});

// ── Upload photos ──
app.post(
  "/api/events/:eventId/upload",
  upload.array("photos", 100),
  async (req, res) => {
    const { eventId } = req.params;

    const eventCheck = await pool.query(
      "SELECT id FROM events WHERE id = $1",
      [eventId]
    );
    if (eventCheck.rows.length === 0) {
      return res.status(404).json({ error: "Event not found" });
    }

    if (!req.files || req.files.length === 0) {
      return res.status(400).json({ error: "No files uploaded" });
    }

    const results = [];
    let successCount = 0;
    let totalFaces = 0;

    for (const file of req.files) {
      const fileResult = { filename: file.originalname, status: "pending" };

      try {
        // 1. Upload to Supabase Storage
        const ext = file.originalname.split(".").pop() || "jpg";
        const storagePath = `${eventId}/${crypto.randomUUID()}.${ext}`;
        const fileBuffer = fs.readFileSync(file.path);

        const { error: uploadError } = await supabase.storage
          .from(STORAGE_BUCKET)
          .upload(storagePath, fileBuffer, {
            contentType: file.mimetype,
            upsert: false,
          });

        if (uploadError) throw new Error(uploadError.message);

        // 2. Save photo record
        const photoResult = await pool.query(
          `INSERT INTO photos (event_id, original_filename, storage_path, mime_type, file_size)
           VALUES ($1, $2, $3, $4, $5) RETURNING id`,
          [eventId, file.originalname, storagePath, file.mimetype, file.size]
        );
        const photoId = photoResult.rows[0].id;

        // 3. Send to AI service for face detection
        const form = new FormData();
        form.append("file", fs.createReadStream(file.path), {
          filename: file.originalname,
          contentType: file.mimetype,
        });

        const aiResponse = await axios.post(
          `${AI_URL}/extract-embedding`,
          form,
          { headers: form.getHeaders(), timeout: 120000 }
        );

        // 4. Save each face embedding
        let photoFaces = 0;
        if (aiResponse.data.faces && aiResponse.data.faces.length > 0) {
          for (const face of aiResponse.data.faces) {
            const vectorStr = `[${face.embedding.join(",")}]`;
            await pool.query(
              `INSERT INTO face_embeddings (photo_id, embedding, facial_area, confidence)
               VALUES ($1, $2::vector, $3, $4)`,
              [
                photoId,
                vectorStr,
                JSON.stringify(face.facial_area),
                face.confidence || 0,
              ]
            );
            photoFaces++;
          }
        }

        // 5. Mark photo as processed
        await pool.query(
          "UPDATE photos SET processed = TRUE, face_count = $2 WHERE id = $1",
          [photoId, photoFaces]
        );

        fileResult.status = "success";
        fileResult.photoId = photoId;
        fileResult.facesDetected = photoFaces;
        successCount++;
        totalFaces += photoFaces;
      } catch (err) {
        fileResult.status = "error";
        fileResult.error = err.message;
        console.error(`Failed: ${file.originalname}:`, err.message);
      } finally {
        try { fs.unlinkSync(file.path); } catch {}
      }

      results.push(fileResult);
    }

    res.json({
      message: `Processed ${successCount}/${req.files.length} photos, found ${totalFaces} faces`,
      totalFiles: req.files.length,
      successCount,
      totalFaces,
      results,
    });
  }
);

// ── Match selfie ──
app.post("/api/match", upload.single("selfie"), async (req, res) => {
  if (!req.file) {
    return res.status(400).json({ error: "No selfie image provided" });
  }

  res.setTimeout(25000, () => {
    res.status(504).json({ error: "Match timed out. Try selecting a specific event." });
  });

  const { eventId, threshold } = req.body;
  const similarityThreshold = parseFloat(threshold) || 0.45;

  // 1. Get selfie embedding from AI service
  const form = new FormData();
  form.append("file", fs.createReadStream(req.file.path), {
    filename: "selfie.jpg",
    contentType: "image/jpeg",
  });

  const aiResponse = await axios.post(
    `${AI_URL}/extract-embedding`,
    form,
    { headers: form.getHeaders(), timeout: 25000 }
  );

  if (!aiResponse.data.faces || aiResponse.data.faces.length === 0) {
    return res.status(400).json({
      error: "No face detected in selfie. Please try with better lighting.",
    });
  }

  const selfieEmbedding = aiResponse.data.faces[0].embedding;
  const vectorStr = `[${selfieEmbedding.join(",")}]`;

  // 2. Search pgvector for similar faces
  let query, params;
  if (eventId) {
    query = `
      SELECT fe.photo_id, fe.facial_area, p.storage_path, p.original_filename,
             p.file_size, p.event_id,
             1 - (fe.embedding <=> $1::vector) AS similarity
      FROM face_embeddings fe
      JOIN photos p ON p.id = fe.photo_id
      WHERE p.event_id = $2
        AND 1 - (fe.embedding <=> $1::vector) > $3
      ORDER BY similarity DESC
      LIMIT 50
    `;
    params = [vectorStr, eventId, similarityThreshold];
  } else {
    query = `
      SELECT fe.photo_id, fe.facial_area, p.storage_path, p.original_filename,
             p.file_size, p.event_id, e.name AS event_name,
             1 - (fe.embedding <=> $1::vector) AS similarity
      FROM face_embeddings fe
      JOIN photos p ON p.id = fe.photo_id
      JOIN events e ON e.id = p.event_id
      WHERE 1 - (fe.embedding <=> $1::vector) > $2
      ORDER BY similarity DESC
      LIMIT 50
    `;
    params = [vectorStr, similarityThreshold];
  }

  const matchResult = await pool.query({ text: query, values: params, query_timeout: 20000 });

  // Deduplicate — keep highest similarity per photo
  const seen = new Map();
  for (const row of matchResult.rows) {
    const existing = seen.get(row.photo_id);
    if (
      !existing ||
      parseFloat(row.similarity) > parseFloat(existing.similarity)
    ) {
      seen.set(row.photo_id, row);
    }
  }

  // 3. Generate public URLs from Supabase Storage
  const matches = Array.from(seen.values()).map((match) => {
    const { data } = supabase.storage
      .from(STORAGE_BUCKET)
      .getPublicUrl(match.storage_path);

    return {
      photoId: match.photo_id,
      filename: match.original_filename,
      similarity: parseFloat(parseFloat(match.similarity).toFixed(4)),
      similarityPercent: Math.round(parseFloat(match.similarity) * 100),
      fileSize: match.file_size,
      eventId: match.event_id,
      eventName: match.event_name || null,
      downloadUrl: data.publicUrl,
    };
  });

  try { fs.unlinkSync(req.file.path); } catch {}
  res.json({ matchCount: matches.length, threshold: similarityThreshold, matches });
});

// ── Error handler ──
app.use((err, req, res, next) => {
  console.error("Error:", err);
  res.status(500).json({ error: err.message || "Internal server error" });
});

// ── Start ──
const PORT = process.env.PORT || 3001;
app.listen(PORT, () => {
  console.log(`API running on port ${PORT}`);

  // Keep-alive ping every 14 minutes to prevent Render free tier sleep
  const SELF_URL = process.env.RENDER_EXTERNAL_URL || `http://localhost:${PORT}`;
  const AI_PING = process.env.AI_SERVICE_URL;

  setInterval(async () => {
    try {
      await axios.get(`${SELF_URL}/api/health`, { timeout: 10000 });
      console.log("Keep-alive: self ping ok");
    } catch (e) {
      console.log("Keep-alive: self ping failed", e.message);
    }
    if (AI_PING) {
      try {
        await axios.get(`${AI_PING}/health`, { timeout: 10000 });
        console.log("Keep-alive: AI ping ok");
      } catch (e) {
        console.log("Keep-alive: AI ping failed", e.message);
      }
    }
  }, 14 * 60 * 1000);
});
