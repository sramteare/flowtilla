use std::sync::Arc;

use flowtilla_router::api::ReplicaBackend;
use flowtilla_server::routes::ServerConfig;
use flowtilla_server::testing::TestServer;

pub async fn start_raised<F>(
    models: &[&str],
    backends: Vec<Arc<dyn ReplicaBackend>>,
    configure: F,
) -> Result<TestServer, Box<dyn std::error::Error>>
where
    F: Fn(&mut ServerConfig),
{
    let server = TestServer::start_with(models, backends, configure).await?;
    server.raise().await?;
    Ok(server)
}
