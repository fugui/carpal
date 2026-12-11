/** CarPal 本地 RDB 表结构定义（Version 1），与 docs/02-design/03-database-schema.md 保持一致 */
export const RDB_NAME = 'carpal.db';
export const RDB_VERSION = 1;

export const DDL_STATEMENTS: string[] = [
  `CREATE TABLE IF NOT EXISTS trips (
    trip_id TEXT PRIMARY KEY,
    start_time INTEGER NOT NULL,
    end_time INTEGER NOT NULL DEFAULT 0,
    start_road TEXT NOT NULL DEFAULT '',
    end_road TEXT NOT NULL DEFAULT ''
  )`,
  'CREATE INDEX IF NOT EXISTS idx_trips_start_time ON trips(start_time DESC)',
  `CREATE TABLE IF NOT EXISTS vehicles (
    plate_no TEXT PRIMARY KEY,
    vehicle_type TEXT NOT NULL DEFAULT 'car',
    brand_model TEXT NOT NULL DEFAULT '',
    first_seen_at INTEGER NOT NULL,
    last_seen_at INTEGER NOT NULL,
    encounter_count INTEGER NOT NULL DEFAULT 1,
    is_favorite INTEGER NOT NULL DEFAULT 0,
    note TEXT NOT NULL DEFAULT ''
  )`,
  'CREATE INDEX IF NOT EXISTS idx_vehicles_last_seen ON vehicles(last_seen_at DESC)',
  'CREATE INDEX IF NOT EXISTS idx_vehicles_count ON vehicles(encounter_count DESC)',
  `CREATE TABLE IF NOT EXISTS encounters (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trip_id TEXT NOT NULL,
    plate_no TEXT NOT NULL,
    brand_model TEXT NOT NULL DEFAULT '',
    first_seen_at INTEGER NOT NULL,
    last_seen_at INTEGER NOT NULL,
    duration_sec INTEGER NOT NULL DEFAULT 0,
    road_name TEXT NOT NULL DEFAULT '',
    latitude REAL NOT NULL DEFAULT 0,
    longitude REAL NOT NULL DEFAULT 0,
    snapshot_path TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (trip_id) REFERENCES trips(trip_id) ON DELETE CASCADE,
    FOREIGN KEY (plate_no) REFERENCES vehicles(plate_no) ON DELETE CASCADE
  )`,
  'CREATE INDEX IF NOT EXISTS idx_encounters_trip ON encounters(trip_id, last_seen_at DESC)',
  'CREATE INDEX IF NOT EXISTS idx_encounters_plate ON encounters(plate_no, first_seen_at DESC)',
  // 同一行程内同一车牌的同一次同行以 first_seen_at 唯一标识，支持幂等 upsert
  'CREATE UNIQUE INDEX IF NOT EXISTS uq_encounters_session ON encounters(trip_id, plate_no, first_seen_at)'
];
