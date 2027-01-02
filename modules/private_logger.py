from __future__ import annotations

import html
import json
import os
import urllib.parse
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image
from PIL.PngImagePlugin import PngInfo
from modules.flags import OutputFormat
from modules.generation_output import GenerationOutput, replace_text

if TYPE_CHECKING:
    from modules.meta_parser import MetadataParser


def get_current_html_path(generation: GenerationOutput | None):
    if generation is not None and generation.history_path.is_file():
        return str(generation.history_path)
    return None


def log(img, metadata, metadata_parser: MetadataParser | None = None, output_format=None, task=None,
        persist_image=True, *, generation: GenerationOutput | None = None) -> str:
    import args_manager
    import modules.config

    output_format = output_format or modules.config.default_output_format
    temporary = args_manager.args.disable_image_log or not persist_image
    if generation is not None and not temporary:
        image_path = generation.next_image(output_format)
        date_string, local_temp_filename, only_name = generation.relative_folder.as_posix(), str(image_path), image_path.name
    else:
        # Preserve the legacy API for temporary files and callers outside the worker.
        from modules.util import generate_temp_filename
        root = modules.config.temp_path if temporary else modules.config.path_outputs
        date_string, local_temp_filename, only_name = generate_temp_filename(folder=root, extension=output_format)
        os.makedirs(os.path.dirname(local_temp_filename), exist_ok=True)

    parsed_parameters = metadata_parser.to_string(metadata.copy()) if metadata_parser is not None else ''
    image = Image.fromarray(img)
    write_path = local_temp_filename
    if not temporary and generation is not None:
        target = Path(local_temp_filename)
        write_path = str(target.with_name('.' + target.stem + '.writing' + target.suffix))

    if output_format == OutputFormat.PNG.value:
        if parsed_parameters != '':
            pnginfo = PngInfo()
            pnginfo.add_text('parameters', parsed_parameters)
            pnginfo.add_text('fooocus_scheme', metadata_parser.get_scheme().value)
        else:
            pnginfo = None
        image.save(write_path, pnginfo=pnginfo)
    elif output_format in (OutputFormat.JPEG.value, OutputFormat.WEBP.value):
        exif = Image.Exif()
        if metadata_parser is not None:
            from modules.meta_parser import get_exif
            exif = get_exif(parsed_parameters, metadata_parser.get_scheme().value)
        if output_format == OutputFormat.JPEG.value:
            image.save(write_path, quality=95, optimize=True, progressive=True, exif=exif)
        else:
            image.save(write_path, quality=95, lossless=False, exif=exif)
    else:
        image.save(write_path)

    if write_path != local_temp_filename:
        os.replace(write_path, local_temp_filename)
    if temporary:
        return local_temp_filename

    if generation is not None:
        generation.record_image(only_name, metadata, task)

    html_name = os.path.join(os.path.dirname(local_temp_filename), 'log.html')

    css_styles = (
        "<style>"
        "body { background-color: #121212; color: #E0E0E0; } "
        "a { color: #BB86FC; } "
        ".metadata { border-collapse: collapse; width: 100%; } "
        ".metadata .label { width: 15%; } "
        ".metadata .value { width: 85%; font-weight: bold; } "
        ".metadata th, .metadata td { border: 1px solid #4d4d4d; padding: 4px; } "
        ".image-container img { height: auto; max-width: 512px; display: block; padding-right:10px; } "
        ".image-container div { text-align: center; padding: 4px; } "
        "hr { border-color: gray; } "
        "button { background-color: black; color: white; border: 1px solid grey; border-radius: 5px; padding: 5px 10px; text-align: center; display: inline-block; font-size: 16px; cursor: pointer; }"
        "button:hover {background-color: grey; color: black;}"
        "</style>"
    )

    js = (
        """<script>
        function to_clipboard(txt) { 
        txt = decodeURIComponent(txt);
        if (navigator.clipboard && navigator.permissions) {
            navigator.clipboard.writeText(txt)
        } else {
            const textArea = document.createElement('textArea')
            textArea.value = txt
            textArea.style.width = 0
            textArea.style.position = 'fixed'
            textArea.style.left = '-999px'
            textArea.style.top = '10px'
            textArea.setAttribute('readonly', 'readonly')
            document.body.appendChild(textArea)

            textArea.select()
            document.execCommand('copy')
            document.body.removeChild(textArea)
        }
        alert('Parâmetros copiados!\\nCole na caixa de prompt para carregá-los.\\n\\n' + txt);
        }
        </script>"""
    )

    begin_part = f"<!DOCTYPE html><html lang='pt-BR'><head><meta charset='utf-8'><title>IDEAL Fooocus · {date_string}</title>{css_styles}</head><body>{js}<p>Histórico da geração · {date_string}</p>\n<p>A linha Metadata Scheme indica se os parâmetros foram incorporados à imagem.</p><!--fooocus-log-split-->\n\n"
    end_part = f'\n<!--fooocus-log-split--></body></html>'

    middle_part = generation.html_entries if generation is not None else ''

    if generation is None and os.path.exists(html_name):
        existing_split = Path(html_name).read_text(encoding='utf-8').split('<!--fooocus-log-split-->')
        middle_part = existing_split[1] if len(existing_split) == 3 else existing_split[0]

    div_name = only_name.replace('.', '_')
    item = f"<div id=\"{div_name}\" class=\"image-container\"><hr><table><tr>\n"
    item += f"<td><a href=\"{only_name}\" target=\"_blank\"><img src='{only_name}' onerror=\"this.closest('.image-container').style.display='none';\" loading='lazy'/></a><div>{only_name}</div></td>"
    item += "<td><table class='metadata'>"
    for label, key, value in metadata:
        value_txt = html.escape(str(value)).replace('\n', '<br>')
        item += f"<tr><td class='label'>{html.escape(label)}</td><td class='value'>{value_txt}</td></tr>\n"

    if task is not None and 'positive' in task and 'negative' in task:
        full_prompt_details = f"""<details><summary>Prompt positivo</summary>{html.escape(', '.join(task['positive']))}</details>
        <details><summary>Prompt negativo</summary>{html.escape(', '.join(task['negative']))}</details>"""
        item += f"<tr><td class='label'>Prompt completo</td><td class='value'>{full_prompt_details}</td></tr>\n"

    item += "</table>"

    js_txt = urllib.parse.quote(json.dumps({k: v for _, k, v, in metadata}, indent=0), safe='')
    item += f"<br><button onclick=\"to_clipboard('{js_txt}')\">Copiar parâmetros</button>"

    item += "</td>"
    item += "</tr></table></div>\n\n"

    middle_part = item + middle_part

    replace_text(Path(html_name), begin_part + middle_part + end_part)

    print(f'Image generated with private log at: {html_name}')

    if generation is not None:
        generation.html_entries = middle_part

    return local_temp_filename
