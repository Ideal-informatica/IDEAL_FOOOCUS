# Acesso pelo domínio ia.idealinformatica.shop

## Colab

O inicializador usa o pacote público [ideal-tunnel](https://github.com/Ideal-informatica/ideal-tunnel) v1.3.1, com revisão fixada, sem instalar o Gradio do demo. O perfil existente em `Meu Drive/IDEAL/IDEAL-Tunnel-Connector/profiles/colab` é reutilizado. Não compartilhe essa pasta: contém chaves privadas. Pare o notebook de laboratório antes de conectar o Fooocus com a mesma identidade.

- **AUTO** (inclusive notebook permanente anterior): usa WireGuard se encontrar o perfil no Drive; na ausência dele mantém o acesso Gradio público anterior e avisa no console.
- **WIREGUARD**: não abre compartilhamento Gradio. Na primeira conexão, se não houver perfil, informe o endpoint público (IP ou nome DNS sem a porta) e a chave **pública** do MikroTik nos campos do notebook. Os parâmetros são persistidos no perfil. A identidade privada é criada ou reutilizada localmente. Para configurações personalizadas de porta UDP e IP VPN, configure primeiro o perfil no laboratório do IDEAL Tunnel.
- **WIREGUARD_DIRETO**: HTTPS no próprio Fooocus, sem Nginx; exige certificado de origem válido e login local. Veja a seção abaixo.
- **GRADIO**: usa o compartilhamento original, independente do túnel.

O Fooocus escuta em `127.0.0.1:7860`. O WireProxy encaminha exclusivamente esse serviço para a porta HTTP do perfil (padrão 7860) ou HTTPS (padrão 8443, no modo direto) no IP virtual do cliente. Não altera as rotas da VM do Colab nem publica a porta HTTP diretamente na Internet. O túnel inicia após o servidor web, é supervisionado e encerra com a célula. Em caso de queda do Colab, o domínio pode ficar indisponível até iniciar outra sessão autorizada.

Use o endereço de **Upstream Nginx** impresso no console, não assuma os IPs de exemplo abaixo. O log “roteador respondeu” confirma a sondagem pelo túnel, não o DNS ou o proxy.


## Acesso direto sem concentrador Nginx (v2.6.3)

Escolha `MODO_ACESSO=WIREGUARD_DIRETO` no notebook atualizado. Não use essa modalidade com um redirecionamento do TCP/443 que já atenda outro serviço. Se necessário, o Cloudflare permite sobrescrever a porta de origem por hostname em uma Origin Rule e deixar a porta pública do usuário em 443.

### Certificado e login

Confira no Google Drive a pasta privada `Meu Drive/IDEAL/IDEAL-Tunnel-Connector/profiles/colab/ssl`. Se já houver `origin.pem` e `origin.key` válidos para o domínio, eles serão reutilizados. Se não houver, em Cloudflare > SSL/TLS > Origin Server, crie um certificado Origin CA para **ia.idealinformatica.shop** (PEM) e salve somente o certificado como `origin.pem` e a chave correspondente como `origin.key` nessa pasta. Nunca envie chaves privadas por chat, não versione nem compartilhe a pasta. A opção Full (strict) não aceita um certificado autoassinado comum.

Na primeira inicialização com um certificado válido, o Colab solicitará uma senha local para o usuário `ideal`, com pelo menos 12 caracteres e confirmação. A senha não será impressa e o login será persistido como hash com sal no perfil privado. Para acrescentar controle de acesso antes da origem, configure Cloudflare Access para seu endereço de e-mail. O modo direto não cria link Gradio público.

### MikroTik e Cloudflare

O fluxo padrão é HTTPS público 443 > MikroTik dstnat > 10.77.77.2:8443 > WireGuard > 127.0.0.1:7860 (HTTPS). Confirme os endereços/portas no log. O Colab precisa primeiro completar o handshake com o MikroTik; examine somente dados públicos:

```routeros
/interface/wireguard/print proplist=name,listen-port,public-key
/interface/wireguard/peers/print proplist=interface,public-key,allowed-address,last-handshake,rx,tx
/ip/address/print where address~"10.77.77."
```

Configure a regra de dstnat somente para o serviço correto, restringindo a origem aos IPs oficiais da Cloudflare (lista atualizada em https://www.cloudflare.com/ips/), IP público e TCP/443. Faça srcnat **restrito a essa mesma conexão** para o endereço WireGuard do roteador, pois o cliente tem AllowedIPs /32 do roteador. Aplique o filtro forward somente para o fluxo autorizado, preservando os demais serviços. Não exponha o backend TCP diretamente a toda a internet. As regras dependem da interface WAN, WireGuard, firewall e IPs reais; não devem ser aplicadas cegamente.

Aponte o DNS do subdomínio para seu IP público com proxy ativado (nuvem laranja); mantenha SSL/TLS Full (strict), redirecionamento para HTTPS e Cloudflare Access. Não é necessária DMZ nem abertura de uma segunda porta Gradio pública. Sem um concentrador, apenas o serviço HTTPS que for encaminhado por esse TCP/443 estará acessível por essa rota.

A autenticação e o TLS de origem são obrigatórios no modo direto. A versão fixa do Gradio continua sendo a usada pelo Fooocus; não exponha a origem sem restrição. A conexão deve ser validada na infraestrutura real, pois a VM do Colab e o túnel são temporários.

## MikroTik e concentrador

Exemplo apenas para o perfil padrão: roteador VPN `10.77.77.1`, cliente VPN `10.77.77.2`, UDP `51820`, proxy Nginx `192.168.1.2`. Ajuste a interface, portas e endereços aos valores reais.

1. Confira o peer existente, a chave pública impressa pelo Fooocus e seu allowed-address (IP do cliente /32). Se a chave já está cadastrada, não crie outro peer. Confirme a autorização UDP na entrada WAN e a resposta do roteador às sondagens ICMP pelo túnel.
2. A VM proxy precisa alcançar a rede WireGuard pelo MikroTik; se já usa o MikroTik como gateway, normalmente não precisa de rota adicional. O connector limita AllowedIPs ao IP VPN do roteador. Portanto o tráfego TCP vindo do concentrador precisa apresentar esse IP de origem ao cliente. Se ainda não existir uma regra equivalente, crie uma regra `srcnat` **restrita** ao IP do proxy, IP/porta do Fooocus e interface WireGuard, com `to-addresses=10.77.77.1`. Posicione antes de regras genéricas que capturariam o mesmo tráfego. Autorize apenas esse fluxo no firewall de encaminhamento, com retorno estabelecido/relacionado.
3. No concentrador, teste antes de criar o proxy:

```bash
curl --connect-timeout 5 --max-time 15 -I http://10.77.77.2:7860/
```

Se não houver resposta HTTP, resolva primeiro handshake, roteamento, srcnat e filtros. Não abra a porta 7860 na WAN. Uma resposta HTTP (inclusive 401/302, dependendo da autenticação) indica conectividade ao serviço.

## Nginx com TLS na origem

Crie/usufrua de um registro DNS do subdomínio apontando para o concentrador, não para a VM temporária do Colab. Se usar Cloudflare, mantenha **Full (strict)** com certificado válido para o domínio no Nginx. O segmento entre Nginx e Fooocus usa HTTP dentro da VPN criptografada.

Proteja o domínio com Cloudflare Access ou autenticação equivalente antes de publicar. Exemplo de configuração de Nginx com autenticação HTTP Basic, para adaptar ao certificado existente e ao padrão local de vhosts. Crie o arquivo de senhas com `htpasswd` em local privado fora da raiz web (não sobrescreva um arquivo preexistente). O `map` deve estar no contexto `http` somente uma vez, com nome de variável único.

```nginx
map $http_upgrade $ideal_ia_connection {
    default upgrade;
    '' close;
}

server {
    listen 80;
    server_name ia.idealinformatica.shop;
    return 301 https://$host$request_uri;
}

server {
    listen 443 ssl;
    server_name ia.idealinformatica.shop;
    ssl_certificate /etc/letsencrypt/live/ia.idealinformatica.shop/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/ia.idealinformatica.shop/privkey.pem;

    auth_basic "IDEAL Fooocus";
    auth_basic_user_file /etc/nginx/ideal-ia.htpasswd;
    client_max_body_size 100M;

    location / {
        proxy_pass http://10.77.77.2:7860;
        proxy_http_version 1.1;
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection $ideal_ia_connection;
        proxy_set_header Authorization "";
        proxy_buffering off;
        proxy_read_timeout 3600s;
        proxy_send_timeout 3600s;
    }
}
```

Substitua a porta e o IP pelos valores do log e confirme que os certificados já existem. Valide com `sudo nginx -t` antes de recarregar. Não execute alterações às cegas em outro proxy já ativo. Se estiver usando Nginx Proxy Manager, utilize o mesmo upstream HTTP, habilite WebSocket Support, TLS e uma Access List restrita. O acesso público continua dependendo do proxy/DNS/TLS, do perfil ativo e das regras do provedor Colab. Nenhuma alteração no roteador, DNS ou proxy é feita automaticamente pelo notebook.
