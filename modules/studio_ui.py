"""Studio tabs for the existing Gradio Blocks; all paths live in ProjectStore."""
import secrets
from pathlib import Path

from modules.batch_generation import MAX_IMAGES, image_count
from modules.studio_store import parse_prompt_rows, resource_snapshot


def build_studio(gr, root, worker, controls, fields, editor, lora_controls, config, flags, max_seed):
    store = worker.project_store()

    # Gradio 3.41.2's Dropdown supports string choices, not (label, value).
    # Use an immutable ID suffix and resolve it against the persisted records.
    def choice(record, label="name"):
        return f'{record[label]} · {record["id"][:12]}'

    def choices(records, label="name"):
        return [choice(r, label) for r in records]

    def selected_id(selected, records):
        if not selected:
            return None
        suffix = str(selected).rsplit(" · ", 1)[-1]
        matches = [r["id"] for r in records if r["id"] == suffix or r["id"][:12] == suffix]
        if len(matches) != 1:
            raise gr.Error("Seleção inválida ou desatualizada. Atualize a lista.")
        return matches[0]

    def update_choices(records, current=None):
        values = choices(records)
        selected = next((choice(r) for r in records if r["id"] == current), None)
        return gr.update(choices=values, value=selected)

    def queue_view(selected=None):
        jobs = list(reversed(store.jobs()))
        profiles = {p["id"]: p["name"] for p in store.profiles()}
        states = {"queued": "Na fila", "running": "Gerando", "paused": "Pausado", "failed": "Erro",
                  "completed": "Concluído", "single_operation": "Concluído (operação única)", "cancelled": "Cancelado"}
        rows = [[j["title"], profiles.get(j["profile"], "—"), states.get(j["status"], j["status"]),
                 f'{j["next_index"]}/{j["requested"]}', j["generated"], j.get("attempts", 0),
                 (j.get("error") or "")] for j in jobs]
        options = [f'{j["title"]} · {states.get(j["status"], j["status"])} · {j["id"][:12]}' for j in jobs]
        suffix = str(selected or "").rsplit(" · ", 1)[-1]
        current = next((v for j, v in zip(jobs, options) if j["id"] == suffix or j["id"][:12] == suffix), None)
        return rows, gr.update(choices=options, value=current)

    def queue_action(selected, action):
        if not selected:
            raise gr.Error("Selecione um trabalho.")
        try:
            message = worker.queue_action(selected_id(selected, store.jobs()), action)
            rows, dropdown = queue_view(selected)
            return message, rows, dropdown
        except (OSError, ValueError, RuntimeError) as exc:
            raise gr.Error(str(exc))

    def load_text(file):
        if file is None:
            return gr.update()
        path = Path(file.name if hasattr(file, "name") else file)
        if path.stat().st_size > 2 * 1024 * 1024:
            raise gr.Error("Arquivo de texto maior que 2 MB.")
        return path.read_text(encoding="utf-8-sig")

    def queued_variations(text, count, profile_id, randomize, *current_values):
        try:
            rows = parse_prompt_rows(text, default_count=count)
            # Validate all rows and the profile before creating any jobs.
            if profile_id:
                profile_id = selected_id(profile_id, store.profiles())
                profile, saved, reference = store.profile_settings(profile_id, worker.settings_signature())
                template = list(saved)
            else:
                profile, reference = None, None
                template = list(current_values)
            prepared = []
            for row in rows:
                args = list(template)
                variation = row["prompt"]
                if profile:
                    args[fields["prompt"]] = ", ".join(v for v in (profile["identity"], variation) if v)
                    args[fields["negative"]] = ", ".join(v for v in (profile["negative"], row["negative"]) if v)
                    if reference is not None:
                        # Actual FaceSwap/ImagePrompt controls, not a cosmetic profile setting.
                        if "ip_image" not in fields:
                            raise ValueError("A configuração atual não possui entrada Image Prompt.")
                        args[fields["input_checkbox"]] = True
                        args[fields["current_tab"]] = "ip"
                        args[fields["ip_image"]] = reference
                        args[fields["ip_type"]] = flags.cn_ip_face
                        args[fields["ip_stop"]] = profile["stop"]
                        args[fields["ip_weight"]] = profile["weight"]
                        for name in ("mix_vary", "mix_inpaint", "debug_cn", "debug_inpaint"):
                            args[fields[name]] = False
                else:
                    args[fields["prompt"]] = variation
                    if row["negative"] is not None:
                        args[fields["negative"]] = row["negative"]
                args[fields["image_number"]] = image_count(row["count"], config.default_max_image_number)
                seed = row["seed"]
                if seed is None:
                    if randomize:
                        seed = secrets.randbelow(max_seed + 1)
                    else:
                        try:
                            seed = int(args[fields["seed"]])
                        except (ValueError, TypeError):
                            seed = 0
                if not 0 <= seed <= max_seed:
                    raise ValueError("Seed fora do intervalo aceito.")
                args[fields["seed"]] = str(seed)
                # Validate the actual constructor, including all advanced settings.
                worker.AsyncTask(list(args), defer_output=True)
                prepared.append((args, row["title"]))
            total = 0
            created = 0
            for args, title in prepared:
                job, _ = worker.enqueue_args(args, title=title, profile=profile_id or None)
                total += job["requested"]
                created += 1
            data, dropdown = queue_view()
            return f"{created} trabalhos adicionados · {total} imagens solicitadas.", data, dropdown
        except (OSError, ValueError, RuntimeError) as exc:
            raise gr.Error(str(exc))

    def profile_save(selected, name, identity, negative, reference, stop, weight, *current_values):
        try:
            item = store.save_profile(name, identity, negative, list(current_values), worker.settings_signature(),
                                      reference, stop, weight, key=selected_id(selected, store.profiles()))
            return ("Perfil salvo com as configurações atuais do Fooocus.",
                    update_choices(store.profiles(), item["id"]), update_choices(store.profiles(), item["id"]),
                    update_choices(store.profiles()))
        except (OSError, ValueError) as exc:
            raise gr.Error(str(exc))

    def profile_load(selected):
        if not selected:
            return "", "", "", None, .9, .75, {}
        try:
            p, args, ref = store.profile_settings(selected_id(selected, store.profiles()), worker.settings_signature())
            info = {"Modelo base": args[fields["base_model"]], "Seed": args[fields["seed"]],
                    "Estilos": args[fields["styles"]], "LoRAs": [args[i] for i in fields["lora_indices"]]}
            return p["name"], p["identity"], p["negative"], ref, p["stop"], p["weight"], info
        except (OSError, ValueError) as exc:
            raise gr.Error(str(exc))

    def prompt_save(selected, name, pos, neg):
        try:
            p = store.save_prompt(name, pos, neg, key=selected_id(selected, store.prompts()))
            return update_choices(store.prompts(), p["id"]), "Prompt salvo."
        except (OSError, ValueError) as exc:
            raise gr.Error(str(exc))

    def prompt_load(selected):
        if not selected:
            return "", "", ""
        p = store.prompt(selected_id(selected, store.prompts()))
        return p["name"], p["positive"], p["negative"]

    def prompt_apply(selected):
        if not selected:
            raise gr.Error("Selecione um prompt.")
        p = store.prompt(selected_id(selected, store.prompts()))
        return p["positive"], p["negative"]

    def remove_prompt(selected):
        if not selected:
            raise gr.Error("Selecione um prompt.")
        store.remove_record("prompt", selected_id(selected, store.prompts()))
        return update_choices(store.prompts()), "", "", "", "Prompt removido."

    def gallery_view(page, profile, favorites):
        page, total, relatives = store.gallery(page, profile=selected_id(profile, store.profiles()), favorites_only=favorites)
        fav = store.favorites()
        values = [(str(store.image(p)), ("★ " if p in fav else "") + Path(p).name) for p in relatives]
        opts = relatives  # Use full relative paths so duplicate names are unambiguous.
        return values, gr.update(choices=opts, value=[]), gr.update(choices=opts, value=None), gr.update(choices=opts, value=None), page, f"Página {page} de {max(1,(total+23)//24)} · {total} imagens"

    def mark_favorite(selected, enabled, page, profile, favorites):
        if not selected:
            raise gr.Error("Selecione imagens.")
        store.favorite(selected, enabled)
        return gallery_view(page, profile, favorites)

    def compare(a, b):
        if not a or not b:
            raise gr.Error("Selecione duas imagens.")
        return str(store.image(a)), str(store.image(b)), store.image_metadata(a), store.image_metadata(b)

    def zip_selected(selected):
        return store.export_zip(selected or [], config.temp_path)

    def save_loras(name, *values):
        item = store.save_loras(name, values)
        return update_choices(store.loras(), item["id"]), "Coleção salva."

    def apply_loras(selected):
        if not selected:
            raise gr.Error("Selecione uma coleção.")
        values = store.lora(selected_id(selected, store.loras()))["values"]
        if len(values) != len(lora_controls):
            raise gr.Error("Quantidade de slots incompatível com a configuração atual.")
        for i in range(1, len(values), 3):
            if values[i] != "None" and values[i] not in config.lora_filenames:
                raise gr.Error("LoRA não encontrada: " + str(values[i]))
        return values

    def delete_loras(selected):
        if not selected:
            raise gr.Error("Selecione uma coleção.")
        store.remove_record("lora", selected_id(selected, store.loras()))
        return update_choices(store.loras()), "Coleção removida. Modelos preservados."

    with gr.Accordion("IDEAL Studio", open=True):
        with gr.Tabs():
            with gr.Tab("Fila de geração"):
                with gr.Row():
                    queue_refresh = gr.Button("Atualizar fila")
                    job_select = gr.Dropdown(label="Trabalho", choices=[], interactive=True)
                    queue_pause = gr.Button("Pausar")
                    queue_resume = gr.Button("Retomar")
                    queue_cancel = gr.Button("Cancelar pendente")
                queue_status = gr.Markdown()
                queue_table = gr.Dataframe(headers=["Trabalho", "Personagem", "Estado", "Processadas",
                                                    "Geradas", "Tentativas", "Erro"], interactive=False)
                gr.Markdown("Trabalhos pendentes e interrompidos pela VM são retomados na próxima sessão. Pausas manuais aguardam Retomar.")
                with gr.Row():
                    queue_profile = gr.Dropdown(label="Personagem (opcional)", choices=choices(store.profiles()), interactive=True)
                    queue_count = gr.Slider(1, MAX_IMAGES, value=10, step=1, label="Imagens por prompt")
                    queue_random = gr.Checkbox(value=True, label="Seed aleatória quando não informada")
                queue_text = gr.Textbox(label="Prompts ou variações", lines=7,
                                      placeholder="Um prompt por linha ou CSV: prompt,negative_prompt,images,seed,title")
                queue_file = gr.File(label="Importar TXT/CSV", file_types=[".txt", ".csv"], type="file")
                queue_add = gr.Button("Adicionar à fila", variant="primary")
                queue_message = gr.Markdown()
                queue_file.change(load_text, queue_file, queue_text, queue=False)
                queue_refresh.click(queue_view, job_select, [queue_table, job_select], queue=False)
                for button, action in ((queue_pause,"pause"), (queue_resume,"resume"), (queue_cancel,"cancel")):
                    button.click(lambda selected, a=action: queue_action(selected, a), job_select,
                                 [queue_status, queue_table, job_select], queue=False)
                queue_add.click(queued_variations, [queue_text, queue_count, queue_profile, queue_random] + controls,
                                [queue_message, queue_table, job_select], queue=False)
                root.load(lambda: queue_view(), outputs=[queue_table, job_select], queue=False)
            with gr.Tab("Influenciadores"):
                profile_select = gr.Dropdown(label="Perfil salvo", choices=choices(store.profiles()), interactive=True)
                profile_new = gr.Button("Novo perfil")
                profile_name = gr.Textbox(label="Nome da personagem")
                profile_identity = gr.Textbox(label="Identidade fixa", lines=4, placeholder="Características permanentes da personagem")
                profile_negative = gr.Textbox(label="Prompt negativo fixo", lines=3)
                with gr.Row():
                    profile_reference = gr.Image(label="Referência facial (opcional)", type="numpy", height=240)
                    with gr.Column():
                        profile_stop = gr.Slider(0, 1, value=.9, step=.01, label="Stop At")
                        profile_weight = gr.Slider(0, 2, value=.75, step=.01, label="Força FaceSwap")
                        profile_settings = gr.JSON(label="Opções salvas")
                gr.Markdown("Salve a identidade, referência e os modelos, LoRAs e opções atuais do Fooocus. Use o perfil na fila com diferentes roupas, poses e cenários.")
                profile_save_btn = gr.Button("Salvar perfil e configurações atuais", variant="primary")
                profile_message = gr.Markdown()
                profile_select.change(profile_load, profile_select,
                                     [profile_name, profile_identity, profile_negative, profile_reference,
                                      profile_stop, profile_weight, profile_settings], queue=False)
                profile_new.click(lambda: (gr.update(value=None),"","","",None,.9,.75,{}),
                                  outputs=[profile_select, profile_name, profile_identity, profile_negative,
                                           profile_reference, profile_stop, profile_weight, profile_settings], queue=False)
            with gr.Tab("Prompts"):
                prompt_select = gr.Dropdown(label="Biblioteca de prompts", choices=choices(store.prompts()), interactive=True)
                prompt_name = gr.Textbox(label="Nome")
                prompt_pos = gr.Textbox(label="Prompt positivo", lines=5)
                prompt_neg = gr.Textbox(label="Prompt negativo", lines=3)
                with gr.Row():
                    prompt_new = gr.Button("Novo")
                    prompt_save_btn = gr.Button("Salvar")
                    prompt_load_btn = gr.Button("Aplicar no Fooocus", variant="primary")
                    prompt_delete = gr.Button("Remover selecionado")
                prompt_message = gr.Markdown()
                prompt_select.change(prompt_load, prompt_select, [prompt_name,prompt_pos,prompt_neg], queue=False)
                prompt_new.click(lambda:(gr.update(value=None),"","",""),outputs=[prompt_select,prompt_name,prompt_pos,prompt_neg],queue=False)
                prompt_save_btn.click(prompt_save,[prompt_select,prompt_name,prompt_pos,prompt_neg],[prompt_select,prompt_message],queue=False)
                prompt_load_btn.click(prompt_apply,prompt_select,[editor["prompt"],editor["negative"]],queue=False)
                prompt_delete.click(remove_prompt,prompt_select,[prompt_select,prompt_name,prompt_pos,prompt_neg,prompt_message],queue=False)
            with gr.Tab("Galeria"):
                with gr.Row():
                    gallery_profile = gr.Dropdown(label="Personagem (todas se vazio)", choices=choices(store.profiles()), interactive=True)
                    gallery_favorites = gr.Checkbox(label="Somente favoritos")
                    gallery_page = gr.Number(label="Página", value=1, precision=0)
                    gallery_refresh = gr.Button("Atualizar galeria")
                gallery_info = gr.Markdown()
                gallery = gr.Gallery(label="Imagens no Drive", columns=4, height=500, object_fit="contain")
                gallery_sel = gr.Dropdown(label="Selecionar imagens desta página", choices=[], multiselect=True, interactive=True)
                with gr.Row():
                    favorite_add = gr.Button("Marcar favoritos")
                    favorite_del = gr.Button("Remover favoritos")
                    zip_button = gr.Button("Exportar ZIP")
                    zip_favorites = gr.Button("Exportar todos os favoritos")
                zip_output = gr.File(label="Arquivo ZIP")
                with gr.Row():
                    compare_a = gr.Dropdown(label="Imagem A", choices=[], interactive=True)
                    compare_b = gr.Dropdown(label="Imagem B", choices=[], interactive=True)
                    compare_btn = gr.Button("Comparar")
                with gr.Row():
                    with gr.Column():
                        image_a = gr.Image(label="Imagem A", type="filepath", height=300)
                        meta_a = gr.JSON(label="Parâmetros A")
                    with gr.Column():
                        image_b = gr.Image(label="Imagem B", type="filepath", height=300)
                        meta_b = gr.JSON(label="Parâmetros B")
                gallery_inputs = [gallery_page, gallery_profile, gallery_favorites]
                gallery_outputs = [gallery, gallery_sel, compare_a, compare_b, gallery_page, gallery_info]
                gallery_refresh.click(gallery_view, gallery_inputs, gallery_outputs, queue=False)
                gallery_profile.change(gallery_view, gallery_inputs, gallery_outputs, queue=False)
                gallery_favorites.change(gallery_view, gallery_inputs, gallery_outputs, queue=False)
                favorite_add.click(lambda selected,*v:mark_favorite(selected,True,*v), [gallery_sel]+gallery_inputs,gallery_outputs,queue=False)
                favorite_del.click(lambda selected,*v:mark_favorite(selected,False,*v), [gallery_sel]+gallery_inputs,gallery_outputs,queue=False)
                zip_button.click(zip_selected,gallery_sel,zip_output,queue=False)
                zip_favorites.click(lambda:store.export_zip(sorted(store.favorites()),config.temp_path),outputs=zip_output,queue=False)
                compare_btn.click(compare,[compare_a,compare_b],[image_a,image_b,meta_a,meta_b],queue=False)
            with gr.Tab("Coleções LoRA"):
                lora_select = gr.Dropdown(label="Coleção", choices=choices(store.loras()), interactive=True)
                lora_name = gr.Textbox(label="Nome da coleção")
                with gr.Row():
                    lora_save_btn = gr.Button("Salvar LoRAs atuais")
                    lora_apply_btn = gr.Button("Aplicar no Fooocus", variant="primary")
                    lora_delete_btn = gr.Button("Remover coleção")
                lora_message = gr.Markdown()
                installed = gr.Textbox(label="LoRAs disponíveis", value="\n".join(config.lora_filenames), interactive=False, lines=8)
                lora_save_btn.click(save_loras,[lora_name]+lora_controls,[lora_select,lora_message],queue=False)
                lora_apply_btn.click(apply_loras,lora_select,lora_controls,queue=False)
                lora_delete_btn.click(delete_loras,lora_select,[lora_select,lora_message],queue=False)
            with gr.Tab("Monitor"):
                resource_refresh = gr.Button("Atualizar recursos e desempenho")
                resource_info = gr.JSON(label="CPU, RAM, GPU, disco e desempenho da fila")
                resource_refresh.click(lambda: resource_snapshot(store, config.temp_path, include_storage=True), outputs=resource_info, queue=False)
                root.load(lambda: resource_snapshot(store, config.temp_path), outputs=resource_info, queue=False)
        profile_save_btn.click(profile_save,
                               [profile_select, profile_name, profile_identity, profile_negative, profile_reference,
                                profile_stop, profile_weight] + controls,
                               [profile_message, profile_select, queue_profile, gallery_profile], queue=False)
