FROM node:24-alpine AS base
ENV PNPM_HOME="/pnpm"
ENV PATH="$PNPM_HOME:$PATH"

FROM base AS build
WORKDIR /app

# Clone upstream inside the Docker build so the .git metadata required by
# Cobalt's runtime version detection is present in the build stage.
RUN apk add --no-cache git python3 alpine-sdk
RUN git clone --depth 1 https://github.com/imputnet/cobalt.git /app

RUN corepack enable
RUN --mount=type=cache,id=pnpm,target=/pnpm/store \
    pnpm install --prod --frozen-lockfile

RUN pnpm deploy --filter=@imput/cobalt-api --prod /prod/api

FROM base AS api
WORKDIR /app

COPY --from=build --chown=node:node /prod/api /app
COPY --from=build --chown=node:node /app/.git /app/.git

COPY --chown=node:node entrypoint.sh /app/entrypoint.sh
USER node
EXPOSE 10000
CMD [ "sh", "/app/entrypoint.sh" ]
