# 数据库与本地存储设计（relationalStore）

本文档定义 CarPal 车伴基于 `@kit.ArkData`（`relationalStore` SQLite 引擎）的本地持久化表结构、索引策略及抓拍图片存储清理规范。

---

## 1. ER 关系概览

```mermaid
erDiagram
    TRIPS ||--o{ ENCOUNTERS : "包含"
    VEHICLES ||--o{ ENCOUNTERS : "对应同行记录"

    TRIPS {
        TEXT trip_id PK
        INTEGER start_time
        INTEGER end_time
        TEXT start_road
        TEXT end_road
    }

    VEHICLES {
        TEXT plate_no PK
        TEXT vehicle_type
        TEXT brand_model
        INTEGER first_seen_at
        INTEGER last_seen_at
        INTEGER encounter_count
        INTEGER is_favorite
        TEXT note
    }

    ENCOUNTERS {
        INTEGER id PK
        TEXT trip_id FK
        TEXT plate_no FK
        TEXT brand_model
        INTEGER first_seen_at
        INTEGER last_seen_at
        INTEGER duration_sec
        TEXT road_name
        REAL latitude
        REAL longitude
        TEXT snapshot_path
    }
```

---

## 2. 建表 DDL（RDB Version 1）

### 2.1 `trips`（行程表）
```sql
CREATE TABLE IF NOT EXISTS trips (
    trip_id     TEXT PRIMARY KEY,
    start_time  INTEGER NOT NULL,
    end_time    INTEGER NOT NULL DEFAULT 0,
    start_road  TEXT NOT NULL DEFAULT '',
    end_road    TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_trips_start_time ON trips(start_time DESC);
```

### 2.2 `vehicles`（车辆历史档案表）
以标准车牌号 `plate_no` 为唯一主键，汇总跨行程的历史累计同行统计。
```sql
CREATE TABLE IF NOT EXISTS vehicles (
    plate_no         TEXT PRIMARY KEY,
    vehicle_type     TEXT NOT NULL DEFAULT 'car',
    brand_model      TEXT NOT NULL DEFAULT '',
    first_seen_at    INTEGER NOT NULL,
    last_seen_at     INTEGER NOT NULL,
    encounter_count  INTEGER NOT NULL DEFAULT 1,
    is_favorite      INTEGER NOT NULL DEFAULT 0,
    note             TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_vehicles_last_seen ON vehicles(last_seen_at DESC);
CREATE INDEX IF NOT EXISTS idx_vehicles_count ON vehicles(encounter_count DESC);
```

### 2.3 `encounters`（单次同行明细表）
记录每次行程中与特定车辆同行的起止时间、累计时长与地点快照。
```sql
CREATE TABLE IF NOT EXISTS encounters (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    trip_id        TEXT NOT NULL,
    plate_no       TEXT NOT NULL,
    brand_model    TEXT NOT NULL DEFAULT '',
    first_seen_at  INTEGER NOT NULL,
    last_seen_at   INTEGER NOT NULL,
    duration_sec   INTEGER NOT NULL DEFAULT 0,
    road_name      TEXT NOT NULL DEFAULT '',
    latitude       REAL NOT NULL DEFAULT 0,
    longitude      REAL NOT NULL DEFAULT 0,
    snapshot_path  TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (trip_id) REFERENCES trips(trip_id) ON DELETE CASCADE,
    FOREIGN KEY (plate_no) REFERENCES vehicles(plate_no) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_encounters_trip ON encounters(trip_id, last_seen_at DESC);
CREATE INDEX IF NOT EXISTS idx_encounters_plate ON encounters(plate_no, first_seen_at DESC);
```

---

## 3. 缩略图与存储空间治理

1. **抓拍策略**：每次同行会话仅保存 **1 张** 裁剪后的车辆局部低清缩略图（JPEG 质量 `70%`，长边不超过 `480px`，单张 `< 40 KB`），存放于应用沙箱 `filesDir/snapshots/{tripId}/`。
2. **隐私开关**：“仅存车牌不存图”开启时，跳过抓拍落盘，`snapshot_path` 置空。
3. **自动清理**：应用启动或结束行程时检查沙箱保留策略（默认保留最近 30 天或最多 500 张缩略图），超出阈值按时间淘汰旧文件并同步清空对应 `snapshot_path`。
4. **一键清空**：用户触发“清空全部历史数据”时，在同一事务内清空三张表并递归删除 `filesDir/snapshots/` 下所有文件。
