import { Globe, Power } from "lucide-react"

import { cn } from "cn"
import { SectionHead } from "@/components/services"
import { StatusDot } from "@/components/status"
import { Empty, EmptyDescription, EmptyHeader, EmptyMedia, EmptyTitle } from "@/components/ui/empty"
import { Button } from "@/components/ui/button"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import type { Site } from "@/lib/types"

function joinList(values: unknown[] | undefined): string {
  const items = (values ?? []).map((v) => String(v ?? "").trim()).filter(Boolean)
  return items.length ? items.join(", ") : "—"
}


export function Sites({ sites, canWrite, onToggle }: {
  sites: Site[]
  canWrite: boolean
  onToggle: (id: string, enabled: boolean) => Promise<boolean>
}) {
  return (
    <section id="sites" className="scroll-mt-28">
      <SectionHead
        title="Sites"
        meta={sites.length ? `${sites.filter((s) => s.enabled !== false).length} of ${sites.length} joined` : undefined}
      />
      {sites.length === 0 ? (
        <Empty className="border bg-card">
          <EmptyHeader>
            <EmptyMedia variant="icon">
              <Globe strokeWidth={1.75} />
            </EmptyMedia>
            <EmptyTitle>No remote sites</EmptyTitle>
            <EmptyDescription>
              Add a site so its Protect console adopts this Keystone and streams detections back over the tunnel. Each join
              is one command on the site: keystone announce --site &lt;id&gt;.
            </EmptyDescription>
          </EmptyHeader>
        </Empty>
      ) : (
        <div className="overflow-hidden rounded-lg border bg-card">
          <Table>
            <TableHeader>
              <TableRow className="hover:bg-transparent">
                <TableHead className="h-10 pl-4 text-xs font-medium text-muted-foreground">Site</TableHead>
                <TableHead className="hidden h-10 text-xs font-medium text-muted-foreground sm:table-cell">Console</TableHead>
                <TableHead className="hidden h-10 text-xs font-medium text-muted-foreground lg:table-cell">Mask</TableHead>
                <TableHead className="hidden h-10 text-xs font-medium text-muted-foreground lg:table-cell">Aliases</TableHead>
                <TableHead className="h-10 pr-4 text-right text-xs font-medium text-muted-foreground">Enabled</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {sites.map((site) => {
                const enabled = site.enabled !== false
                return (
                  <TableRow key={String(site.id)}>
                    <TableCell className="max-w-56 pl-4">
                      <div className="flex items-center gap-2.5">
                        <span className="grid size-4 place-items-center text-muted-foreground">
                          <Globe className="size-4" strokeWidth={1.75} />
                        </span>
                        <span className="truncate font-medium">{String(site.id)}</span>
                      </div>
                    </TableCell>
                    <TableCell className="hidden font-mono text-[13px] sm:table-cell">
                      {String(site.controller_host ?? "—")}
                    </TableCell>
                    <TableCell className="hidden text-[13px] lg:table-cell">
                      {String(site.mask_prefix ?? "") || "—"}
                    </TableCell>
                    <TableCell className="hidden text-[13px] text-muted-foreground lg:table-cell" title={`Console IPs: ${joinList(site.controller_ips)} · Trusted peers: ${joinList(site.trusted_peers)}`}>
                      {joinList(site.aliases)}
                    </TableCell>
                    <TableCell className="pr-4 text-right">
                      <div className="flex items-center justify-end gap-2">
                        <StatusDot tone={enabled ? "ok" : "off"} />
                        {canWrite && enabled ? (
                          <Button
                            variant="ghost"
                            size="sm"
                            className="h-7 gap-1.5 px-2 text-[13px]"
                            title="Disconnect this site"
                            onClick={() => void onToggle(String(site.id), false)}
                          >
                            <Power className="size-3.5" strokeWidth={1.75} />
                            <span className="text-muted-foreground">Disable</span>
                          </Button>
                        ) : canWrite && !enabled ? (
                          <span className="text-[13px] text-muted-foreground">Off</span>
                        ) : (
                          <span className="text-[13px] text-muted-foreground">{enabled ? "On" : "Off"}</span>
                        )}
                      </div>
                    </TableCell>
                  </TableRow>
                )
              })}
            </TableBody>
          </Table>
        </div>
      )}
      {sites.some((s) => s.enabled === false) && (
        <p className={cn("mt-3 text-xs text-muted-foreground")}>
          Disabled sites keep their configuration and can be re-enabled from this dashboard once
          controller.api_key is set; the edit itself is a single PUT to api/sites.
        </p>
      )}
    </section>
  )
}
