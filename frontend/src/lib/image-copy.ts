import { showToast, xcnApi, type AttachmentMeta, type ImageCopyPayload } from "@/lib/api";

export type ImageCopyTarget =
  | {
      source: "comfy";
      filename: string;
      subfolder?: string;
      type?: string;
    }
  | {
      source: "attachment";
      filename: string;
      comfy_filename?: string;
      comfy_subfolder?: string;
      comfy_type?: string;
    };

export function buildAttachmentCopyTarget(att: AttachmentMeta): ImageCopyTarget | null {
  const url = String(att.url || "").trim();
  const isLocalAtt =
    Boolean(att.filename) &&
    !att.missing &&
    (!url || url.startsWith("/xcn_every_prompt/attachments/"));

  if (isLocalAtt) {
    return {
      source: "attachment",
      filename: att.filename,
      ...(att.comfy_filename
        ? {
            comfy_filename: att.comfy_filename,
            comfy_subfolder: att.subfolder || "",
            comfy_type: att.comfy_type || "output",
          }
        : {}),
    };
  }

  if (att.comfy_filename || att.filename) {
    return {
      source: "comfy",
      filename: att.comfy_filename || att.filename,
      subfolder: att.subfolder || "",
      type: att.comfy_type || "output",
    };
  }
  return null;
}

export function inferImageCopyTargetFromUrl(rawUrl?: string | null): ImageCopyTarget | null {
  const url = String(rawUrl || "").trim();
  if (!url) return null;
  try {
    const parsed = new URL(url, typeof window !== "undefined" ? window.location.origin : "http://127.0.0.1");
    const attPrefix = "/xcn_every_prompt/attachments/";
    if (parsed.pathname.startsWith(attPrefix)) {
      const encodedName = parsed.pathname.slice(attPrefix.length);
      const filename = decodeURIComponent(encodedName).split("/").pop() || "";
      if (filename) {
        return { source: "attachment", filename };
      }
    }
    if (parsed.pathname === "/view" || parsed.pathname.endsWith("/view")) {
      const filename = parsed.searchParams.get("filename") || "";
      if (filename) {
        return {
          source: "comfy",
          filename,
          subfolder: parsed.searchParams.get("subfolder") || "",
          type: parsed.searchParams.get("type") || "output",
        };
      }
    }
  } catch {
    // ignore malformed URL
  }
  return null;
}

export async function copyPluginImage(
  target: ImageCopyTarget,
  opts?: { includeMetadata?: boolean; silent?: boolean }
): Promise<{ ok: boolean; via: string; hasGenerationMetadata?: boolean }> {
  const includeMetadata = Boolean(opts?.includeMetadata);
  const payload: ImageCopyPayload =
    target.source === "comfy"
      ? {
          source: "comfy",
          filename: target.filename,
          subfolder: target.subfolder || "",
          type: target.type || "output",
          include_metadata: includeMetadata,
        }
      : {
          source: "attachment",
          filename: target.filename,
          include_metadata: includeMetadata,
          ...(target.comfy_filename
            ? {
                comfy_filename: target.comfy_filename,
                comfy_subfolder: target.comfy_subfolder || "",
                comfy_type: target.comfy_type || "output",
              }
            : {}),
        };

  try {
    const res = await xcnApi.copyImage(payload);
    if (res.copied_via === "os_clipboard") {
      if (!opts?.silent) {
        if (includeMetadata) {
          showToast(
            res.has_generation_metadata
              ? "已复制图片（携带完整 ComfyUI 生成信息与插件标识）"
              : "已复制图片（原图无 ComfyUI 生成信息，已写入插件标识）"
          );
        } else {
          showToast("已复制图片（已去除生成信息，含 XCN 插件标识）");
        }
      }
      return {
        ok: true,
        via: "os_clipboard",
        hasGenerationMetadata: res.has_generation_metadata,
      };
    }

    // Remote client or non-Windows fallback: fetch backend-encoded PNG and write via Browser Clipboard API
    const exportUrl = res.export_url;
    if (!exportUrl) {
      throw new Error("未返回可导出的图片地址");
    }
    if (typeof navigator === "undefined" || !navigator.clipboard?.write || typeof ClipboardItem === "undefined") {
      throw new Error("当前浏览器环境不支持写入图片剪贴板（请使用本机访问或 HTTPS）");
    }
    const blobRes = await fetch(exportUrl, { cache: "no-store" });
    if (!blobRes.ok) {
      throw new Error(`拉取图片失败 (${blobRes.status})`);
    }
    const pngBlob = await blobRes.blob();
    await navigator.clipboard.write([new ClipboardItem({ "image/png": pngBlob })]);
    if (!opts?.silent) {
      showToast(
        includeMetadata
          ? "已通过浏览器复制图片（携带生成信息与插件标识）"
          : "已通过浏览器复制图片"
      );
    }
    return {
      ok: true,
      via: "browser_fallback",
      hasGenerationMetadata: res.has_generation_metadata,
    };
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err || "复制图片失败");
    if (!opts?.silent) {
      showToast(`复制图片失败：${msg}`, true);
    }
    return { ok: false, via: "error" };
  }
}
