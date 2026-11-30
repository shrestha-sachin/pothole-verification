import { useCallback, useEffect, useRef, useState } from 'react';
import L from 'leaflet';
import 'leaflet/dist/leaflet.css';
import { Download, ExternalLink, MapPin } from 'lucide-react';
import { api } from '../api/client';
import { Callout, ProvenanceTag, StatusBadge } from '../components/ui';
import type { MapFeature, WorkspaceRole } from '../types/platform';

const MARKER_COLOR: Record<string, string> = {
  confirmed: '#15803D',
  unreviewed: '#D97706',
  rejected: '#B91C1C',
  uncertain: '#475569',
};

export function MapPage({
  role,
  onSelectReport,
  notify,
}: {
  role: WorkspaceRole;
  onSelectReport: (eventId: string) => void;
  notify: (msg: string, isError?: boolean) => void;
}) {
  const [features, setFeatures] = useState<MapFeature[]>([]);
  const [anchors, setAnchors] = useState<Array<Record<string, unknown>>>([]);
  const [unlocatedCount, setUnlocatedCount] = useState(0);
  const [notice, setNotice] = useState('');
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [statusFilter, setStatusFilter] = useState('all');
  const [tileMode, setTileMode] = useState<'osm' | 'grid'>('osm');

  const mapContainerRef = useRef<HTMLDivElement | null>(null);
  const mapInstanceRef = useRef<L.Map | null>(null);
  const layerGroupRef = useRef<L.LayerGroup | null>(null);
  const tileLayerRef = useRef<L.TileLayer | null>(null);

  const loadMap = useCallback(async () => {
    try {
      const res = await api.getMapFeatures(role);
      setFeatures(res.features);
      setAnchors(res.inspection_anchors);
      setUnlocatedCount(res.unlocated_reports_count);
      setNotice(res.gps_integrity_notice);
    } catch (err) {
      notify(err instanceof Error ? err.message : 'Unable to fetch map features', true);
    }
  }, [notify, role]);

  useEffect(() => {
    loadMap();
  }, [loadMap]);

  const visibleFeatures = features.filter((f) => statusFilter === 'all' || f.review_status === statusFilter);

  useEffect(() => {
    if (!mapContainerRef.current || mapInstanceRef.current) return;
    // Default view centered over Green Bay, WI civic area (used only as viewport anchor, never fabricated pins)
    const map = L.map(mapContainerRef.current, { preferCanvas: false }).setView([44.5133, -88.0133], 12);
    const group = L.layerGroup().addTo(map);
    mapInstanceRef.current = map;
    layerGroupRef.current = group;

    return () => {
      map.remove();
      mapInstanceRef.current = null;
      layerGroupRef.current = null;
    };
  }, []);

  useEffect(() => {
    const map = mapInstanceRef.current;
    if (!map) return;
    if (tileLayerRef.current) {
      map.removeLayer(tileLayerRef.current);
      tileLayerRef.current = null;
    }
    if (tileMode === 'osm') {
      const tl = L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
        maxZoom: 19,
        attribution: '&copy; OpenStreetMap contributors',
      });
      tl.on('tileerror', () => {
        // Silently degrade to clean coordinate canvas if environment is offline
        if (mapContainerRef.current) {
          mapContainerRef.current.style.background = '#E2E8F0';
        }
      });
      tl.addTo(map);
      tileLayerRef.current = tl;
    }
  }, [tileMode]);

  useEffect(() => {
    const map = mapInstanceRef.current;
    const group = layerGroupRef.current;
    if (!map || !group) return;
    group.clearLayers();

    const bounds: Array<[number, number]> = [];
    for (const f of visibleFeatures) {
      bounds.push([f.lat, f.lon]);
      const isSelected = f.event_id === selectedId;
      const color = MARKER_COLOR[f.review_status] || '#2563EB';
      const marker = L.circleMarker([f.lat, f.lon], {
        radius: isSelected ? 10 : 7,
        color: isSelected ? '#142B45' : '#FFFFFF',
        weight: isSelected ? 3 : 2,
        fillColor: color,
        fillOpacity: 0.9,
      });
      marker.bindTooltip(`${f.road_name} (${f.review_status})`);
      marker.on('click', () => {
        setSelectedId(f.event_id);
      });
      marker.addTo(group);
    }

    for (const a of anchors) {
      const lat = Number(a.lat);
      const lon = Number(a.lon);
      if (Number.isFinite(lat) && Number.isFinite(lon)) {
        bounds.push([lat, lon]);
        L.circleMarker([lat, lon], {
          radius: 6,
          color: '#142B45',
          weight: 2,
          fillColor: '#2563EB',
          fillOpacity: 0.65,
        })
          .bindTooltip(`Inspection Corridor: ${String(a.title)} (${String(a.location_provenance)})`)
          .addTo(group);
      }
    }

    if (bounds.length > 0 && !selectedId) {
      map.fitBounds(bounds, { padding: [36, 36], maxZoom: 15 });
    }
  }, [anchors, selectedId, visibleFeatures]);

  const focusFeature = (f: MapFeature) => {
    setSelectedId(f.event_id);
    mapInstanceRef.current?.setView([f.lat, f.lon], 16, { animate: true });
  };

  return (
    <div>
      <div className="rl-page-head">
        <div>
          <h1 className="rl-page-title">Municipal Road Infrastructure Map</h1>
          <p className="rl-page-subtitle">
            Geolocated reports synced directly with verification status and coordinate provenance. Zero fabricated pins.
          </p>
        </div>
        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
          <select
            className="rl-select"
            style={{ width: 170 }}
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value)}
            aria-label="Filter map markers by status"
          >
            <option value="all">All Visible Statuses</option>
            <option value="confirmed">Confirmed Reports</option>
            <option value="unreviewed">Pending Review</option>
            <option value="uncertain">Uncertain</option>
          </select>
          <button
            type="button"
            className="rl-btn rl-btn-sm"
            onClick={() => setTileMode((m) => (m === 'osm' ? 'grid' : 'osm'))}
          >
            {tileMode === 'osm' ? 'Switch to Clean Grid' : 'Enable Street Basemap'}
          </button>
          {role !== 'public_contributor' && (
            <a className="rl-btn rl-btn-sm" href={`/api/reports/export/geojson?role=${role}`} download>
              <Download size={14} /> GeoJSON
            </a>
          )}
        </div>
      </div>

      {notice && (
        <Callout tone="info" title="GPS Provenance & Privacy Boundary">
          {notice}{' '}
          {unlocatedCount > 0 && (
            <strong>
              ({unlocatedCount} report(s) currently have no verified coordinates and appear only in the Reports Registry.)
            </strong>
          )}
        </Callout>
      )}

      <div className="rl-grid-2">
        <div className="rl-card" style={{ padding: 0, overflow: 'hidden' }}>
          <div
            ref={mapContainerRef}
            style={{ width: '100%', height: 470, background: '#E2E8F0' }}
            aria-label="Interactive road infrastructure map"
          />
          <div style={{ padding: '8px 12px', borderTop: '1px solid var(--rl-border)', display: 'flex', gap: 14, flexWrap: 'wrap', fontSize: 12 }}>
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
              <span style={{ width: 10, height: 10, borderRadius: '50%', background: '#15803D', display: 'inline-block' }} /> Confirmed
            </span>
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
              <span style={{ width: 10, height: 10, borderRadius: '50%', background: '#D97706', display: 'inline-block' }} /> Pending Review
            </span>
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
              <span style={{ width: 10, height: 10, borderRadius: '50%', background: '#2563EB', display: 'inline-block' }} /> Inspection Anchor
            </span>
          </div>
        </div>

        <div className="rl-card">
          <div className="rl-card-head">
            <h2 className="rl-section-title" style={{ margin: 0 }}>
              Located Reports ({visibleFeatures.length})
            </h2>
            <MapPin size={16} color="#64748B" />
          </div>

          {visibleFeatures.length ? (
            <div className="rl-table-wrap" style={{ maxHeight: 440, overflowY: 'auto' }}>
              <table className="rl-table">
                <thead>
                  <tr>
                    <th>Report / Road</th>
                    <th>Status</th>
                    <th>Provenance</th>
                    <th>Action</th>
                  </tr>
                </thead>
                <tbody>
                  {visibleFeatures.map((f) => (
                    <tr
                      key={f.event_id}
                      className={selectedId === f.event_id ? 'selected' : ''}
                      onClick={() => focusFeature(f)}
                      style={{ cursor: 'pointer' }}
                    >
                      <td>
                        <div style={{ fontWeight: 500 }}>{f.road_name}</div>
                        <div className="mono" style={{ fontSize: 11, color: 'var(--rl-text-secondary)' }}>
                          {f.lat.toFixed(5)}, {f.lon.toFixed(5)}
                        </div>
                      </td>
                      <td>
                        <StatusBadge status={f.review_status} />
                        <div style={{ fontSize: 11, color: 'var(--rl-text-secondary)', marginTop: 2 }}>
                          {f.maintenance_status.replaceAll('_', ' ')}
                        </div>
                      </td>
                      <td>
                        <ProvenanceTag provenance={f.location_provenance} />
                      </td>
                      <td>
                        {role !== 'public_contributor' && (
                          <button
                            type="button"
                            className="rl-btn rl-btn-sm"
                            onClick={(e) => {
                              e.stopPropagation();
                              onSelectReport(f.event_id);
                            }}
                          >
                            Details <ExternalLink size={12} />
                          </button>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div style={{ fontSize: 13, color: 'var(--rl-text-secondary)', padding: '20px 0' }}>
              No geolocated reports available for the current filter and role. Municipal inspectors can assign verified pin coordinates directly inside any Report Detail drawer.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
